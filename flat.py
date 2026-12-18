import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from pengpt import (IGNORE_INDEX, PenDataset, Vectors, _merge_heads, _split_heads, apply_rotary, augment, alter, bend, pen_rotary_tables,
                    rms_norm)

# One row of a batch is several documents end to end, and one document is one writer's words in the order they were written:
#     BOS  t h e WORD <ink> END  q u i c k WORD <ink> END ...
# Text is told, so it is never a target. Every token carries (document, block, writer, x, y). A token sees what came before it in its
# own document; tokens that share a block (the letters of one word, the patches of one picture) also see each other both ways.
READ, STOP, PATCH, EXTRA = 256, 257, 258, 259
BLOCK = 128


def visible(q, k, before, near, kept=None):
    ok = before if near is None else before & (near | k["pinned"])
    ok = ok if kept is None else ok & kept
    return (q["doc"] == k["doc"]) & (ok | ((q["block"] > 0) & (q["block"] == k["block"])))


def dense_mask(q, k, lookback=0):
    q, k = ({name: t.unsqueeze(dim) for name, t in side.items()} for side, dim in ((q, 2), (k, 1)))
    apart = q["order"] - k["order"]
    kept = k["kept"] | (apart == 0) if "kept" in k else None
    return visible(q, k, apart >= 0, apart < lookback if lookback else None, kept)[:, None]


def flex_mask(facts, lookback=0):
    from torch.nn.attention.flex_attention import BlockMask
    B, T = facts["doc"].shape
    assert T % BLOCK == 0, f"flex attention wants a row length divisible by {BLOCK}, not {T}"

    def rule(b, h, i, j):
        q, k = ({name: t[b, at] for name, t in facts.items() if name != "order"} for at in (i, j))
        return visible(q, k, i >= j, i - j < lookback if lookback else None, k["kept"] | (i == j) if "kept" in k else None)

    n, tiles = T // BLOCK, {name: t.view(B, -1, BLOCK) for name, t in facts.items()}
    low, high, at = tiles["doc"].amin(-1), tiles["doc"].amax(-1), torch.arange(n, device=facts["doc"].device)
    gap = (at[:, None] - at) * BLOCK
    share = (low[:, :, None] <= high[:, None]) & (low[:, None] <= high[:, :, None])
    whole = (low[:, :, None] == high[:, :, None]) & (low[:, None] == high[:, None]) & (low[:, :, None] == low[:, None])
    some, every = gap >= 0, gap > 0
    if lookback:
        some = some & ((gap - BLOCK + 1 < lookback) | tiles["pinned"].any(-1)[:, None])
        every = every & ((gap + BLOCK - 1 < lookback) | tiles["pinned"].all(-1)[:, None])
    if "kept" in facts:
        every = every & tiles["kept"].all(-1)[:, None]
    last, first = tiles["block"][:, :, -1:], tiles["block"][:, None, :, 0]
    # A prompt crossing tile boundaries stays bidirectional even beyond the lookback.
    across = (gap < 0) & (last > 0) & (last == first)
    some, full = share & (some | across | across.transpose(-1, -2)), whole & every
    some = some & ~full
    count, where = (lambda m: m.sum(-1)[:, None].int()), (lambda m: m.int().argsort(dim=-1, descending=True, stable=True)[:, None].int())
    return BlockMask.from_kv_blocks(count(some), where(some), count(full), where(full), BLOCK_SIZE=BLOCK, mask_mod=rule)


class FlatDataset(PenDataset):
    eval_rows = 16

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.deltas = self.stroke_tok.token_deltas()
        some = np.random.default_rng(0).choice(self.indices, min(200, len(self.indices))) if len(self.indices) else []
        ink = self.stroke_tok.encode_many([self.bank_points[i] for i in some]) if len(some) else []
        self.word_tokens = np.mean([len(t) + 2 + len(self.bank_texts[i].encode()) for t, i in zip(ink, some)]) if len(some) else 0

    def draw(self, rng):
        cfg, documents, room = self.cfg, [], 1.2 * (self.cfg.max_seq_length + 1) / self.word_tokens + 4
        while room > 0:
            group = self.groups[rng.choice(len(self.groups), p=self.group_p)]
            n = int(min(len(group), room + 1, np.exp(rng.uniform(0, np.log(cfg.max_words + 1)))))
            chosen = rng.choice(group, n, replace=False)
            words = [self.bank_points[i] for i in chosen]
            if self.augment:
                altering, how = cfg.stroke_swap or cfg.stroke_reverse or cfg.loop_start, bend(cfg, rng)
                words = [augment(alter(w, cfg, rng) if altering else w, cfg, rng, False, how) for w in words]
            documents.append((chosen, words))
            room -= n
        return documents

    def document(self, words, aim=None):
        st, V = self.stroke_tok, self.stroke_tok.vocab_size
        tokens, block, aims = [[st.BOS]], [[0]], [[False]]
        for k, (text, ink) in enumerate(words):
            told = np.frombuffer(text.encode(), np.uint8).astype(np.int64) + V
            tokens += [told, [st.WORD], ink, [st.END]]
            block += [np.full(len(told), k + 1), np.zeros(len(ink) + 2, int)]
            aims += [np.zeros(len(told) + 1, bool), np.full(len(ink) + 1, aim is None or k == aim)]
        return [np.concatenate(parts) for parts in (tokens, block, aims)]

    def row(self, documents, length):
        st, held = self.stroke_tok, [np.concatenate([d[j] for d, _ in documents]) for j in range(3)]
        sizes = [len(d[0]) for d, _ in documents]
        blocks = np.cumsum([0] + [d[1].max() for d, _ in documents])[:-1]
        doc, writer = np.repeat(np.arange(len(documents)), sizes), np.repeat([w for _, w in documents], sizes)
        block = np.where(held[1] > 0, held[1] + np.repeat(blocks, sizes), 0)
        tokens, aims = held[0][:length + 1], held[2][:length + 1]
        n = min(len(tokens), length)
        X, Y, C = np.full(length, st.PAD, np.int64), np.full(length, IGNORE_INDEX, np.int64), np.zeros((length, 5), np.int32)
        X[:n], C[:n, 0], C[n:, 0] = tokens[:n], doc[:n], len(documents)
        Y[:len(tokens) - 1] = np.where(aims[1:], tokens[1:], IGNORE_INDEX)
        C[:n, 1], C[:n, 2] = block[:n], writer[:n]
        C[:, 3:] = self.pen(X)
        return torch.from_numpy(X), torch.from_numpy(C), torch.from_numpy(Y), torch.zeros(1, dtype=torch.uint8)

    def pen(self, tokens):
        special = tokens >= self.stroke_tok.PAD
        xy = np.where(special[:, None], 0, self.deltas[np.where(special, 0, tokens)]).cumsum(0)
        return xy - xy[np.maximum.accumulate(np.where(special, np.arange(len(tokens)), 0))]

    def batch(self, indices):
        drawn = [np.random.default_rng([self.seed, int(i)]) for i in indices]
        drawn = [(rng, self.draw(rng)) for rng in drawn]
        ink, rows = iter(self.stroke_tok.encode_many([w for _, docs in drawn for _, words in docs for w in words])), []
        for rng, docs in drawn:
            made = []
            for chosen, words in docs:
                drop = np.zeros(len(chosen), bool)
                if self.augment and self.cfg.label_drop > 0:
                    drop |= rng.random(len(chosen)) < (1 if rng.random() < self.cfg.label_drop else self.cfg.label_drop)
                text = ["" if d else self.bank_texts[i] for i, d in zip(chosen, drop)]
                made.append((self.document([(t, next(ink)) for t in text]), int(self.source_ids[chosen[0]])))
            rows.append(self.row(made, self.cfg.max_seq_length))
        return tuple(torch.stack(t) for t in zip(*rows))

    def examples(self, n, words=4):
        st, rows, told, source = self.stroke_tok, [], [], []
        for k in range(n):
            rng = np.random.default_rng([self.seed, k])
            group = self.groups[rng.choice(len(self.groups), p=self.group_p)]
            chosen = rng.choice(group, min(words, len(group)), replace=False)
            ink = [t for word in st.encode_many([self.bank_points[i] for i in chosen]) for t in ([st.WORD] * 2, word)]
            rows.append(np.concatenate([[st.BOS], *ink[1:], [st.END]]).astype(np.int64))
            told.append(self.encode_text(" ".join(self.bank_texts[i] for i in chosen)))
            source.append(int(self.source_ids[chosen[0]]))
        X = np.full((n, max(map(len, rows))), st.PAD)
        for x, row in zip(X, rows):
            x[:len(row)] = row
        return torch.from_numpy(X), torch.from_numpy(np.stack(told)), torch.tensor(source)

    def make_item(self, tokens, context, source=0):
        text = self.told.tok.decode(context)
        return self.row([(self.document([(text, tokens)]), source)], min(self.cfg.max_seq_length, 1024))

    def primed(self, before, i, encode, length=None):
        words = [(self.bank_texts[j], encode(j)) for j in [*before, i]]
        made = self.document(words, aim=len(before))
        length = length or self.cfg.max_seq_length
        return self.row([(made, 0)], length) if len(made[0]) <= length + 1 else None


class FlatAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.q = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.kv = nn.Linear(cfg.n_embd, 2 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.q_norm, self.k_norm = (nn.RMSNorm(cfg.n_embd // cfg.n_head) if cfg.qk_norm else nn.Identity() for _ in range(2))
        self.n_head = cfg.n_head

    def forward(self, x, rotary, mask, cache=None):
        q = self.q_norm(_split_heads(self.q(x), self.n_head))
        k, v = (_split_heads(t, self.n_head) for t in self.kv(x).chunk(2, -1))
        q, k = apply_rotary(q, *rotary).to(v.dtype), apply_rotary(self.k_norm(k), *rotary).to(v.dtype)
        if cache is not None:
            held, t = cache
            held[:, :, :, t:t + k.size(2)] = torch.stack([k, v])
            k, v = held[:, :, :, :t + k.size(2)]
        if torch.is_tensor(mask):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            from torch.nn.attention.flex_attention import flex_attention
            y = flex_attention(q, k, v, block_mask=mask)
        return self.proj(_merge_heads(y))


class FlatBlock(nn.Module):
    def __init__(self, cfg, depth):
        super().__init__()
        self.attn = FlatAttention(cfg)
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.fc_out = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        if cfg.told_mlp > 0:
            self.told_fc = nn.Linear(cfg.n_embd, cfg.told_mlp * cfg.n_embd, bias=False)
            self.told_fc_out = nn.Linear(cfg.told_mlp * cfg.n_embd, cfg.n_embd, bias=False)
        self.told, self.dropout, self.skip = cfg.told_mlp > 0, cfg.dropout, cfg.path_drop * depth

    def drop(self, branch):
        branch = F.dropout(branch, self.dropout, self.training)
        if self.training and self.skip > 0:
            branch = branch * (torch.rand(len(branch), 1, 1, device=branch.device) >= self.skip) / (1 - self.skip)
        return branch

    def forward(self, x, rotary, mask, ink, cache=None):
        x = x + self.drop(self.attn(rms_norm(x), rotary, mask, cache))
        h = rms_norm(x)
        y = self.fc_out(F.relu(self.fc(h)).square())
        if self.told:
            y = torch.where(ink[..., None], y, self.told_fc_out(F.relu(self.told_fc(h)).square()))
        return x + self.drop(y)


class FlatTransformer(nn.Module):
    def __init__(self, cfg, outputs=None):
        super().__init__()
        assert cfg.vocab_size > 0, "fill in the derived ModelConfig fields first"
        self.cfg, self.n_ink, self.BOS = cfg, cfg.vocab_size, cfg.vocab_size - 1
        self.PAD, self.END, self.WORD, self.n_vocab = self.BOS - 3, self.BOS - 2, self.BOS - 1, cfg.vocab_size + EXTRA
        back = [int(n) for n in cfg.lookback.split(",")]
        self.lookback = [back[i % len(back)] for i in range(cfg.n_layer)]
        self.tok_emb = nn.Embedding(self.n_vocab, cfg.n_embd)
        self.source_emb = nn.Embedding(max(1, cfg.n_sources), cfg.n_embd)
        if cfg.pen_pos_bands > 0:
            self.pen_pos_proj = nn.Linear(4 * cfg.pen_pos_bands, cfg.n_embd, bias=False)
        self.blocks = nn.ModuleList(FlatBlock(cfg, (i + 1) / cfg.n_layer) for i in range(cfg.n_layer))
        self.resid_scale = nn.Parameter(torch.ones(cfg.n_layer))
        self.x0_scale = nn.Parameter(torch.zeros(cfg.n_layer))
        outputs = self.n_ink if outputs is None else outputs
        if outputs not in (self.n_ink, self.n_vocab):
            raise ValueError(f"expected {self.n_ink} or {self.n_vocab} output classes, got {outputs}")
        self.head = nn.Linear(cfg.n_embd, outputs, bias=False)
        self.ahead = nn.ModuleList(nn.Linear(cfg.n_embd, outputs, bias=False) for _ in range(cfg.ahead))
        self.register_buffer("pen_deltas", torch.zeros(cfg.vocab_size, 2, dtype=torch.long))
        self.init_weights()
        print(f"FlatTransformer parameters: {sum(p.numel() for p in self.parameters()):,}")

    @torch.no_grad()
    def init_weights(self):
        s = 3 ** 0.5 * self.cfg.n_embd ** -0.5
        for name, p in self.named_parameters():
            if name.endswith(("attn.proj.weight", "fc_out.weight")):
                nn.init.zeros_(p)
            elif name.endswith("fc.weight"):
                nn.init.uniform_(p, -0.4 * s, 0.4 * s)
            elif name.startswith(("head", "ahead")):
                nn.init.normal_(p, std=0.001)
            elif "emb" in name:
                nn.init.normal_(p, std=0.8)
            elif p.ndim == 2:
                nn.init.uniform_(p, -s, s)

    def facts(self, idx, context):
        facts = dict(doc=context[..., 0], block=context[..., 1], pinned=(idx == self.BOS) | (idx == self.n_ink + PATCH))
        if self.training and self.cfg.key_drop > 0:
            facts["kept"] = (torch.rand(idx.shape, device=idx.device) >= self.cfg.key_drop) | facts["pinned"]
        return facts

    def masks(self, idx, context, flex=None):
        facts, T = self.facts(idx, context), idx.size(1)
        if flex is None:
            flex = self.cfg.flex and self.training and idx.is_cuda and T % BLOCK == 0
        if not flex:
            facts["order"] = torch.arange(T, device=idx.device, dtype=torch.int32).expand(len(idx), -1)
        made = {n: flex_mask(facts, n) if flex else dense_mask(facts, facts, n) for n in set(self.lookback)}
        return [made[n] for n in self.lookback]

    def embed(self, idx, writer, xy):
        if self.training or self.cfg.source_dropout >= 1:
            writer = torch.where(torch.rand(idx.shape, device=idx.device) < self.cfg.source_dropout, 0, writer)
        x = self.tok_emb(idx) + (idx == self.BOS)[..., None] * self.source_emb(writer)
        if self.cfg.pen_pos_bands > 0:
            k = torch.arange(self.cfg.pen_pos_bands, device=idx.device)
            angles = xy[..., None].float() * (torch.pi / 2 ** (k + 1))
            x = x + self.pen_pos_proj(torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2))
        return rms_norm(x)

    def rotary(self, order, xy):
        head_dim = self.cfg.n_embd // self.cfg.n_head
        if self.cfg.pen_rotary:
            return pen_rotary_tables(order, xy, head_dim)
        angles = (order[..., None].float() * 10_000 ** -(torch.arange(0, head_dim, 2, device=xy.device).float() / head_dim))
        return (angles.cos(), angles.sin()) if order.dim() == 1 else (angles.cos()[:, None], angles.sin()[:, None])

    def hidden(self, idx, context, order, masks, caches=None):
        writer, xy = context[..., 2], context[..., 3:]
        if self.training and self.cfg.pen_pos_jitter > 0:
            j = self.cfg.pen_pos_jitter
            xy = xy + torch.randint(-j, j + 1, (len(idx), 1, 2), device=idx.device)
        x, rotary, ink = self.embed(idx, writer, xy), self.rotary(order, xy), idx < self.n_ink
        x0 = x
        for i, block in enumerate(self.blocks):
            x = block(self.resid_scale[i] * x + self.x0_scale[i] * x0, rotary, masks[i], ink, caches[i] if caches else None)
        return rms_norm(x)

    def run(self, idx, context, targets, masks):
        h = self.hidden(idx, context, torch.arange(idx.size(1), device=idx.device), masks)
        bounded = lambda head, h: 15 * torch.tanh(head(h) / 15)
        logits, loss = bounded(self.head, h), None
        if targets is not None:
            price = lambda logits, y: F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE_INDEX,
                                                      label_smoothing=self.cfg.smoothing if self.training else 0.0)
            loss = price(logits, targets)
            if self.training:
                for k, head in enumerate(self.ahead):
                    loss = loss + self.cfg.ahead_weight / len(self.ahead) * price(bounded(head, h[:, :-k - 1]), targets[:, k + 1:])
        return logits, loss

    def _forward(self, run, idx, context, targets):
        context = context[:, :idx.size(1)]
        return run(idx, context, targets, self.masks(idx, context))

    def forward(self, idx, context, targets=None, source=None):
        return self._forward(self.run, idx, context, targets)

    def compiled(self, mode=None):
        run = torch.compile(self.run, mode=mode)
        return lambda idx, context, targets=None, source=None: self._forward(run, idx, context, targets)

    @torch.inference_mode()
    def generate(self, idx, context, max_new_tokens, temperature=1.0, top_k=None, do_sample=True, end_token=None, pad_token=None,
                 source=None, generator=None, guidance=1.0, blank=None):
        was_training, dev, G = self.training, idx.device, 1 if guidance == 1 else 2
        self.eval()
        B, V, WORD, END, cfg = len(idx), self.n_ink, self.WORD, self.END, self.cfg
        head_dim, deltas = cfg.n_embd // cfg.n_head, self.pen_deltas.cpu().numpy()
        texts = [bytes(int(c) - 1 for c in row if 0 < c < 257).split(b" ") for row in context.cpu().numpy()]
        do_sample = torch.as_tensor(do_sample, device=dev).view(-1, 1)
        writers = [0] * B if source is None else source.tolist()
        rows = []
        for given, text in zip(idx.cpu().numpy(), texts):
            done = [w[w != WORD] for w in np.split(given[1:], np.flatnonzero(given[1:] == WORD)) if (w != WORD).any()]
            row = dict(text=text, word=len(done), pending=[self.BOS], order=[-1] * G, block=0, pen=np.zeros(2, int), out=[])
            for k, w in enumerate(done):
                row["pending"] += [V + c for c in text[k]] + [WORD, *w.tolist(), END]
            row["pending"] += [V + c for c in text[len(done)]] + [WORD] if len(done) < len(text) else []
            row["over"] = len(done) >= len(text)
            rows.append(row)
        held = {name: torch.zeros(G * B, 0, dtype=torch.long, device=dev) for name in ("doc", "block", "order")}
        held["pinned"], caches, size, t, new = held["doc"].bool(), None, 0, 0, 0
        while new < max_new_tokens and not all(r["over"] for r in rows):
            S = max(len(r["pending"]) for r in rows)
            tokens, facts = np.full((G * B, S), self.PAD), np.zeros((G * B, S, 6), int)
            facts[:, :, 0] = -1
            for b, r in enumerate(rows):
                at = S - len(r["pending"])
                for i, token in enumerate(r["pending"], at):
                    told = token >= V
                    r["block"] += told and (i == at or r["pending"][i - at - 1] < V)
                    r["pen"] = r["pen"] + deltas[token] if token < self.PAD else np.zeros(2, int)
                    for g in range(G):
                        if g and told:
                            continue
                        tokens[b + g * B, i] = token
                        r["order"][g] += 1
                        facts[b + g * B, i] = 0, r["block"] if told else 0, writers[b], *r["pen"], r["order"][g]
            tokens, facts = torch.from_numpy(tokens).to(dev), torch.from_numpy(facts).to(dev)
            q = dict(doc=facts[..., 0], block=facts[..., 1], order=facts[..., 5], pinned=tokens == self.BOS)
            held = {name: torch.cat([held[name], q[name]], 1) for name in held}
            if t + S > size:
                size = max(2 * size, t + S, 512)
                bigger = [torch.zeros(2, G * B, cfg.n_head, size, head_dim, device=dev) for _ in self.blocks]
                for old, grown in zip(caches or [], bigger):
                    grown[:, :, :, :t] = old[:, :, :, :t]
                caches = bigger
            made = {n: dense_mask(q, held, n) for n in set(self.lookback)}
            h = self.hidden(tokens, facts[..., :5], facts[..., 5], [made[n] for n in self.lookback], [(c, t) for c in caches])
            logits, t, new = 15 * torch.tanh(self.head(h[:, -1]) / 15)[:, :V], t + S, new + 1
            if G == 2:
                told, untold = logits.log_softmax(-1).chunk(2)
                logits = untold + guidance * (told - untold)
            logits = logits / temperature
            logits[:, [self.PAD, self.WORD, self.BOS]] = -float("inf")
            if top_k is not None:
                logits[logits < torch.topk(logits, top_k)[0][:, [-1]]] = -float("inf")
            nxt = torch.where(do_sample, torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator),
                              logits.argmax(-1, keepdim=True))[:, 0].tolist()
            for r, token in zip(rows, nxt):
                if r["over"]:
                    r["pending"] = []
                    continue
                r["pending"] = [token]
                if token != END:
                    r["out"].append(token)
                    continue
                r["word"] += 1
                r["over"] = r["word"] >= len(r["text"])
                r["out"] += [END] if r["over"] else [WORD, WORD]
                r["pending"] += [] if r["over"] else [V + c for c in r["text"][r["word"]]] + [WORD]
        self.train(was_training)
        out = np.full((B, max([len(r["out"]) for r in rows] + [1])), self.PAD)
        for b, r in enumerate(rows):
            out[b, :len(r["out"])] = r["out"]
        return torch.cat([idx, torch.from_numpy(out).to(dev)], 1)


@torch.inference_mode()
def text_rank(model, dataset, device, n=16):
    rows = dataset.indices[:n]
    ink, texts = dataset.stroke_tok.encode_many([dataset.bank_points[i] for i in rows]), [dataset.bank_texts[i] for i in rows]
    made = [[(dataset.document([(text, word)]), 0)] for word in ink for text in texts]
    length = max(len(docs[0][0][0]) for docs in made)
    X, C, Y, _ = (torch.stack(t).to(device) for t in zip(*[dataset.row(docs, length) for docs in made]))
    model.eval()
    logits = torch.cat([model(x, c)[0] for x, c in zip(X.split(64), C.split(64))])
    cost = F.cross_entropy(logits.transpose(1, 2), Y, ignore_index=IGNORE_INDEX, reduction="none").sum(1).view(len(rows), -1)
    model.train()
    return 1 + (cost < cost.diagonal()[:, None]).sum(1).float().mean().item()
