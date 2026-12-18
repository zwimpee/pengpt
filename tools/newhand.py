import argparse
import itertools
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import pengpt as P


def primed(ds, texts, before, i, encode):
    st = ds.stroke_tok
    tokens = np.concatenate([t for j in before for t in (encode(j), [st.WORD] * 2)] + [encode(i)]).astype(np.int64)
    x, c, y, w = ds.make_item(tokens, ds.encode_text(" ".join(texts[j] for j in [*before, i])))
    y[:len(tokens) - len(encode(i))] = P.IGNORE_INDEX
    return x, c, y, w


def hands(texts, writers, part, st, bank, most, scored, seed, limit, threes, room, widest=False, where=None, same=False):
    rng, by, out, tokens = np.random.default_rng(seed), {}, [], {}
    for i, (w, k) in enumerate(zip(writers, part)):
        if w is not None:
            by.setdefault((k, w), []).append(i)
    names = sorted(key for key, rows in by.items() if len(rows) >= most + scored)
    fits = lambda i: len(tokens[i] if i in tokens else tokens.setdefault(i, st.encode_word(bank[i]))) <= room
    for j in rng.permutation(len(names)):
        rows = [int(i) for i in rng.permutation(by[names[j]])]
        brief = [i for i in rows if len(texts[i].encode()) <= 9]
        tokens.update(zip(brief, st.encode_many([bank[i] for i in brief]) if brief else []))
        short = [i for i in brief if len(tokens[i]) <= 56]
        held, pools = short[:scored], [(rows, short[scored:])]
        if where is not None:                                 # held-out words of one page; to learn from, the other pages and that page
            page = next((where[i] for i in short if sum(where[k] == where[i] for k in short) >= scored), None)
            held = [i for i in short if where[i] == page][:scored]
            pools = [([i for i in rows if (where[i] == page) == here], [i for i in short if (where[i] == page) == here and i not in held])
                     for here in (False, True)]
        found = []
        for pool, near in pools:
            first, rest = near[:3], (i for i in pool if i not in held and i not in near[:3] and fits(i))
            if widest:
                words = sorted((i for i in rest if 2 <= len(texts[i]) <= 12), key=lambda i: -np.ptp(bank[i][:, 0]))[:most]
            else:
                words = first + list(itertools.islice(rest, max(most - 3, 0)))
            found.append(dict(first=first, short=near[:3 * (threes or 1)], words=words) if len(first) == 3 and len(words) >= most else None)
        if len(held) == scored and all(found):                # (a writer is kept only if both pools are large enough, so that
            out.append(dict(part=names[j][0], writer=str(names[j][1]), scored=held, **found[same]))   # --apart and --beside score the same words)
        if out and len(out) == limit:
            break
    return sorted(out, key=lambda h: h["part"]), tokens


def ready(model, st, items, who, device, size=1024):
    X, C, Y, _ = (torch.stack(t) for t in zip(*items))
    who, out = torch.as_tensor(who), []
    for r in (X != st.PAD).sum(1).argsort().split(size):
        n = int((X[r] != st.PAD).sum(1).max())
        x, y = X[r, :n].to(device), Y[r, :n].to(device)
        with torch.no_grad():
            e, (c, mask) = model.embed(x, model.pen_deltas[x].cumsum(1)), model.encode_context(C[r].to(device))
        out.append((e, c[:, 1:], mask, P.rotary_tables(n, model.cfg.n_embd // model.cfg.n_head, device), y, who[r].to(device)))
    return out


def nats(model, vectors, batch):
    x, c, mask, rotary, y, who = batch
    logits = model.logits(x, torch.cat([P.rms_norm(vectors)[who][:, None], c], 1), mask, rotary)
    return F.cross_entropy(logits.transpose(1, 2).float(), y, ignore_index=P.IGNORE_INDEX, reduction="none").sum(1), who


@torch.no_grad()
def tokenwise(model, vectors, batches):
    for x, c, mask, rotary, y, who in batches:
        logits = model.logits(x, torch.cat([P.rms_norm(vectors)[who][:, None], c], 1), mask, rotary)
        each = F.cross_entropy(logits.transpose(1, 2).float(), y, ignore_index=P.IGNORE_INDEX, reduction="none")
        yield from ((int(f), row[keep]) for f, row, keep in zip(who, each, y != P.IGNORE_INDEX))


@torch.no_grad()
def cost(model, vectors, batches):
    total = torch.zeros(len(vectors), device=vectors.device)
    for batch in batches:
        total.index_add_(0, *nats(model, vectors, batch)[::-1])
    return total.cpu().numpy()


@torch.no_grad()
def nearest(model, known, batches, n):
    total = torch.zeros(n, len(known), device=known.device)
    for x, c, mask, rotary, y, who in batches:
        for some in torch.arange(len(known), device=known.device).split(max(1, 4096 // len(x))):
            k, slot = len(some), known[some].repeat_interleave(len(x), 0)[:, None]
            logits = model.logits(x.repeat(k, 1, 1), torch.cat([slot, c.repeat(k, 1, 1)], 1), mask.repeat(k, 1, 1, 1), rotary)
            each = F.cross_entropy(logits.transpose(1, 2).float(), y.repeat(k, 1), ignore_index=P.IGNORE_INDEX, reduction="none").sum(1)
            total.index_put_((who.repeat(k), some.repeat_interleave(len(x))), each, accumulate=True)
    return known[total.argmin(1)]


def fit(model, batches, start, steps, rate, prior=None):
    n, device = len(start), start.device
    tokens = torch.zeros(n, device=device)
    for *_, y, who in batches:
        tokens.index_add_(0, who, (y != P.IGNORE_INDEX).sum(1).float())
    free = (start.clone() if prior is None else torch.zeros(n, len(prior), device=device)).requires_grad_(True)
    vectors = (lambda: free) if prior is None else (lambda: start + free @ prior)
    opt = torch.optim.Adam([free], lr=rate)
    for step in range(steps):
        opt.zero_grad()
        if prior is not None:
            opt.param_groups[0]["lr"] = rate * (1 + math.cos(math.pi * step / steps)) / 2
            (free.square().sum() / 2).backward()
        for batch in batches:
            each, who = nats(model, vectors(), batch)
            (each if prior is not None else each / tokens[who]).sum().backward()
        opt.step()
    return vectors().detach()


def ink(model, ds, people, texts, bank, encode, fitted, path, seed):
    table, sources, params, n = model.source_emb, ds.sources, P.SampleParams(top_k=5), len(next(iter(fitted.values())))
    model.source_emb = torch.nn.Embedding.from_pretrained(torch.cat([table.weight, *fitted.values()]))
    ds.sources = sources + [f"new hand {k}" for k in range(n * len(fitted))]
    torch.manual_seed(seed)
    fig, axes = plt.subplots(3 + len(fitted), len(people), figsize=(4.6 * len(people), 0.9 * (3 + len(fitted))), squeeze=False)
    for col, (w, h) in zip(axes.T, people.items()):
        first, new, lines = h["first"], h["scored"][:4], {"the writer": [bank[i] for i in h["scored"][:4]]}
        arms = [("no writer", "", []), ("after reading 3 of their words", "", first)]
        for name, source, before in arms + [(name, f"new hand {k * n + w}", []) for k, name in enumerate(fitted)]:
            said, params.source = " ".join(texts[i] for i in before), source
            lines[name] = [(P.write(model, ds, f"{said} {texts[i]}".strip(), params, [encode(j) for j in before])[0] + [np.zeros((0, 3))])[0]
                           for i in new]
        for k, (ax, (name, words)) in enumerate(zip(col, lines.items())):
            P.plot_words(ax, words, params, "C0" if k else "k")
            ax.set_title(name, fontsize=8, loc="left", pad=1, color="0.35")
    model.source_emb, ds.sources = table, sources
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    p = argparse.ArgumentParser(description="what a few words by a writer the model never saw are worth: read earlier in the row, as the paper "
                                            "scores, or fitted into one new writer vector with every other weight frozen, which the paper shows "
                                            "and does not score. Every row scores the same held-out words of each writer.")
    p.add_argument("checkpoint")
    p.add_argument("--dataset", required=True, help=".hand.parquet files, comma-separated; the writers scored are those the checkpoint was not "
                                                    "trained on, and each is compared with other writers of its own file")
    p.add_argument("--words", default="1,3,10,30", help="how many of a writer's words a vector is fitted to")
    p.add_argument("--scored", type=int, default=8, help="held-out words scored for each writer")
    p.add_argument("--writers", type=int, default=0, help="score only this many writers")
    p.add_argument("--steps", type=int, default=30, help="Adam steps of the plain fit, as in inference/hand.py")
    p.add_argument("--rate", type=float, default=0.3)
    p.add_argument("--prior_steps", type=int, default=100, help="Adam steps of a fit under a prior")
    p.add_argument("--prior_rate", type=float, default=0.2)
    p.add_argument("--spread", type=float, default=1.0, help="width of the prior, in units of the spread of the trained writers")
    p.add_argument("--centre", default="null", choices=("null", "mean"), help="where the prior is centred: on the no-writer vector, or on the "
                                                                              "mean of the trained writers' vectors, at the length the model "
                                                                              "gives every vector in the writer slot")
    p.add_argument("--turn", type=int, default=0, help="also fit under the table prior's widths on directions turned at random, this many "
                                                       "times over: the widths are the table's and the directions are not")
    p.add_argument("--widest", action="store_true", help="fit to the widest of a writer's words of 2 to 12 letters, as the photo demo picks its "
                                                         "words; the words read stay the short ones")
    p.add_argument("--apart", default="", choices=("", "page", "folder"), help="score words of one page of each writer, or of one folder of "
                                                                               "pages, and read and fit only words of the writer's other "
                                                                               "pages; the page is the file's source column")
    p.add_argument("--beside", default="", choices=("", "page", "folder"), help="the control for --apart: score the same words, and read and "
                                                                                "fit only other words of that page or folder")
    p.add_argument("--lookup", action="store_true", help="also score the trained writer whose vector fits a new writer's words best")
    p.add_argument("--threes", default="", help="also read three of a writer's words several times over, different words each time, and "
                                                "average what the first r readings predict, for each r in this comma-separated list")
    p.add_argument("--show", type=int, default=0, help="write the same words in this many of the new hands, to newhand_ink.png")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="out/newhand")
    args = p.parse_args()
    device, ks, paths = P.resolve_device(args.device), [int(k) for k in args.words.split(",")], [q.strip() for q in args.dataset.split(",")]
    model, ckpt = P.load_checkpoint(args.checkpoint, device)
    model.eval().requires_grad_(False)
    assert not model.cfg.pen_rotary, "this tool builds the plain rotary tables"
    cfg, seen = P.restore(ckpt["data_config"]), set(ckpt["sources"])
    st, data = P.stroke_tokenizer(cfg, ckpt["merges"]), P.Strokes(*paths)
    bank, texts, writers, part, paper = P.Bank(data, False), [], [], [], []
    for k, f in enumerate(data.files):
        t, w, good = P.words_of(f, cfg)
        if args.apart or args.beside:
            pages = [f.tables["source"][j] for j in f.cols["source"]]
            paper += pages if "page" in (args.apart, args.beside) else [page.rsplit("/", 1)[0] for page in pages]
        print(f"{P.name_of(paths[k])}: {len(set(w) - seen)} of {len(set(w))} writers are new to the checkpoint", flush=True)
        texts, writers, part = texts + t, writers + [x if g and x not in seen else None for x, g in zip(w, good)], part + [k] * len(t)
    ds = P.PenDataset(bank, texts, [], st, P.Labels(cfg), cfg, augment=False, sources=ckpt["sources"])
    counts = sorted({int(r) for r in args.threes.split(",") if r})
    people, tokens = hands(texts, writers, part, st, bank, max(ks), args.scored, args.seed, args.writers, max(counts, default=0),
                           cfg.max_seq_length - 2, args.widest, paper or None, bool(args.beside))
    n, most, block = len(people), max(ks), {}
    for w, h in enumerate(people):
        block.setdefault(h["part"], []).append(w)
    if min(map(len, block.values()), default=0) < 2:
        raise SystemExit(f"need two unseen writers with {most + args.scored} words in each file; found {[len(b) for b in block.values()]}")
    place = {w: (b, j) for b in block.values() for j, w in enumerate(b)}
    other, among = lambda w, j: place[w][0][(place[w][1] + j) % len(place[w][0])], min(16, *map(len, block.values()))
    encode = lambda i: tokens[i] if i in tokens else tokens.setdefault(i, st.encode_word(bank[i]))
    one, read = lambda i: ds.make_item(encode(i), ds.encode_text(texts[i])), lambda before, i: primed(ds, texts, before, i, encode)
    rows = lambda pick: ready(model, st, *zip(*[(item, w) for w, h in enumerate(people) for item in pick(w, h)]), device)
    table = model.source_emb.weight
    null, home, known = table[:1].expand(n, -1), P.rms_norm(table[:1]), P.rms_norm(table[1:])
    directions = torch.linalg.svd(known - known.mean(0), full_matrices=False)
    unit = directions.S[:, None] / (len(known) - 1) ** 0.5 * directions.Vh
    prior, centre = args.spread * unit, (home if args.centre == "null" else P.rms_norm(known.mean(0, keepdim=True))).expand(n, -1)
    priors = {"table prior": prior, "round prior": torch.eye(prior.shape[1], device=device) * prior.square().sum(1).mean().sqrt()}
    for t in range(args.turn):
        turn = torch.linalg.qr(torch.randn(prior.shape[1], prior.shape[1], generator=torch.Generator().manual_seed(t)))[0]
        priors["turned prior" + f" {t + 1}" * (t > 0)] = prior @ turn.to(prior)
    far = lambda v: float(torch.linalg.solve(unit.T, (P.rms_norm(v) - home).T).norm(dim=0).mean())
    moves = np.array([sum(st.moves(bank[i]) for i in h["scored"]) for h in people], float)
    plain = rows(lambda w, h: [one(i) for i in h["scored"]])
    after = {k: rows(lambda w, h: [read(h["first"][:k], i) for i in h["scored"]]) for k in (1, 3)}
    score = {"alone": cost(model, null, plain), **{f"read {k}": cost(model, null, after[k]) for k in after}}
    if args.centre == "mean":
        score["the trained writers' mean vector"] = cost(model, centre, plain)
    vectors, own_words, fitted_moves, distance, mean = {}, {}, {}, {}, lambda v: v.sum() / moves.sum()
    for k in ks:
        own = rows(lambda w, h: [one(i) for i in h["words"][:k]])
        vectors[k] = fit(model, own, null, args.steps, args.rate)
        score[f"fitted {k}"] = cost(model, vectors[k], plain)
        for name, shape in priors.items():
            vectors[k, name] = fit(model, own, centre, args.prior_steps, args.prior_rate, shape)
            score[f"fitted {k}, {name}"] = cost(model, vectors[k, name], plain)
        if args.lookup:
            score[f"nearest trained writer, by {k}"] = cost(model, nearest(model, known, own, n), plain)
        steps, both = sum(st.moves(bank[i]) for h in people for i in h["words"][:k]), (vectors[k], vectors[k, "table prior"])
        fitted_moves[k], distance[k] = steps / n, [far(v) for v in both]
        own_words[k] = [float(cost(model, v, own).sum() / steps) for v in (null, *both)]
        if k >= 3:
            score[f"fitted {k}, table prior + read 3"] = cost(model, vectors[k, "table prior"], after[3])
        print(f"{k} words: alone {mean(score['alone']):.4f}, fitted {mean(score[f'fitted {k}']):.4f}, "
              + ", ".join(f"{name} {mean(score[f'fitted {k}, {name}']):.4f}" for name in priors), flush=True)
    spare, strangers = lambda w, j: people[other(w, 1 + j % (len(place[w][0]) - 1))]["words"][j], f"fitted {most}, other writers' words"
    others = rows(lambda w, h: [one(spare(w, j)) for j in range(most)])
    mixed = {strangers: fit(model, others, null, args.steps, args.rate),
             strangers + ", table prior": fit(model, others, centre, args.prior_steps, args.prior_rate, prior)}
    if args.lookup:
        score["best trained writer, in hindsight"] = cost(model, nearest(model, known, plain, n), plain)
    turn = lambda j: torch.tensor([other(w, j) for w in range(n)], device=device)
    best, theirs = f"fitted {most}, table prior", lambda j: lambda w, h: [read(people[other(w, j)]["first"], i) for i in h["scored"]]
    swap = {name: np.stack([cost(model, v[turn(j)], plain) for j in range(1, among)])
            for name, v in [(f"fitted {most}", vectors[most]), (best, vectors[most, "table prior"]),
                            ("fitted 3, table prior", vectors.get((3, "table prior")))] if v is not None}
    swap["read 3"] = np.stack([cost(model, null, rows(theirs(j))) for j in range(1, among)])
    rank = {name: 1 + (v < score[name]).sum(0) for name, v in swap.items()}
    score.update({"read 3 of another writer's": swap["read 3"].mean(0), f"fitted {most}, another writer's": swap[f"fitted {most}"].mean(0),
                  best + ", another writer's": swap[best].mean(0), **{name: cost(model, v, plain) for name, v in mixed.items()},
                  f"fitted {most} + read 3": cost(model, vectors[most], after[3])})
    flat, reading = [(w, i) for w, h in enumerate(people) for i in h["scored"]], []
    if counts:
        heard, threes, most_read = [[] for _ in flat], [len(h["short"]) // 3 for h in people], counts[-1]
        for r in range(max(threes)):
            some = [(read(people[w]["short"][3 * r:3 * r + 3], i), f) for f, (w, i) in enumerate(flat) if r < threes[w]]
            for f, each in tokenwise(model, table[:1].expand(len(flat), -1), ready(model, st, *zip(*some), device)):
                heard[f].append(each)
        average = lambda t: math.log(len(t)) - torch.logsumexp(-t, 0)
        a_writer = lambda of: np.bincount([w for w, _ in flat], [float(of(torch.stack(t))) for t in heard], n)
        typical = f"read 3, mean of {most_read} threes"
        score[typical], reading = a_writer(lambda t: t.sum(1).mean()), [("read 3", typical)]
        for r in counts:
            pool, same = f"read 3, {r} threes pooled", f"fitted to those {3 * r}, table prior"
            those = rows(lambda w, h: [one(i) for i in h["short"][:3 * min(r, threes[w])]])
            vector = fit(model, those, centre, args.prior_steps, args.prior_rate, prior)
            score.update({pool: a_writer(lambda t: average(t[:r]).sum()), pool + " by word": a_writer(lambda t: average(t[:r].sum(1, True)).sum()),
                          same: cost(model, vector, plain)})
            reading += [("read 3", pool), (pool, pool + " by word"), (pool, same)]
        score[same + " + read 3"] = cost(model, vector, after[3])
        reading.append((same, same + " + read 3"))
    draws = np.random.default_rng(args.seed).integers(0, n, (4000, n))
    boot = lambda v: v[draws].sum(1) / moves[draws].sum(1)
    span = lambda v: "%+.4f to %+.4f" % tuple(np.quantile(v, [0.025, 0.975]))
    lines = [f"| {n} writers, {args.scored} words each | Nats a pen move | Gain over alone | 95% of writer resamples |", "|---|---|---|---|"]
    lines += [f"| {name} | {mean(v):.4f} | {mean(score['alone']) - mean(v):+.4f} | {span(boot(score['alone']) - boot(v))} |"
              for name, v in score.items()]
    grid = [("fitted {k}", "fitted {k}, table prior"), ("fitted {k}, round prior", "fitted {k}, table prior"),
            *[("fitted {k}, turned prior", "fitted {k}, table prior")] * bool(args.turn), ("read 3", "fitted {k}"),
            ("read 3", "fitted {k}, table prior"), ("fitted {k}, table prior", "fitted {k}, table prior + read 3")]
    beat = lambda a, b: f"{mean(score[a]) - mean(score[b]):+.4f} ({span(boot(score[a]) - boot(score[b]))})" if a in score and b in score else ""
    lines += ["", "| Words fitted (k): second beats first by | " + " | ".join(f"{a} → {b}".format(k="k") for a, b in grid) + " |",
              "|---|" + "---|" * len(grid)]
    lines += [f"| {k} | " + " | ".join(beat(a.format(k=k), b.format(k=k)) for a, b in grid) + " |" for k in ks]
    pairs = [("read 1", "read 3"), ("read 3", "fitted 3, table prior + read 3"), ("read 3", best + " + read 3"),
             *[(name, f"fitted {most}" + name[len(strangers):]) for name in mixed],
             *reading]
    lines += ["", "| Second beats first by | Nats a pen move | 95% of writer resamples |", "|---|---|---|"]
    lines += [f"| {a} → {b} | {mean(score[a]) - mean(score[b]):+.4f} | {span(boot(score[a]) - boot(score[b]))} |"
              for a, b in dict.fromkeys(pairs) if a in score and b in score]
    lines += ["", "| Words fitted | Pen moves fitted, a writer | Those words: no writer | fitted | fitted, table prior | Held-out words: no writer "
              "| fitted | fitted, table prior | Distance from no writer: fitted | fitted, table prior |", "|---|" + "---|" * 9]
    for k in ks:
        held = [mean(score[c]) for c in ("alone", f"fitted {k}", f"fitted {k}, table prior")]
        cells = [f"{fitted_moves[k]:.0f}"] + [f"{v:.4f}" for v in own_words[k] + held] + [f"{d:.1f}" for d in distance[k]]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    shown = [c for c in dict.fromkeys(("alone", "read 3", "fitted 3", "fitted 3, table prior", f"fitted {most}", best, strangers)) if c in score]
    lines += ["", "| By file | Writers | " + " | ".join(shown) + " |", "|---|---|" + "---|" * len(shown)]
    for k, b in sorted(block.items()):
        lines.append(f"| {P.name_of(paths[k])} | {len(b)} | " + " | ".join(f"{score[c][b].sum() / moves[b].sum():.4f}" for c in shown) + " |")
    each, owner = ready(model, st, [one(i) for _, i in flat], list(range(len(flat))), device), torch.tensor([w for w, _ in flat], device=device)
    steps = np.array([st.moves(bank[i]) for _, i in flat], float)
    met = np.array([texts[i] in {texts[j] for j in people[w]["words"]} for w, i in flat])
    a, b = cost(model, null[owner], each), cost(model, vectors[most, "table prior"][owner], each)
    lines += ["", f"| Held-out words whose text | Words | alone | {best} | Gain |", "|---|---|---|---|---|"]
    lines += [f"| {name} | {pick.sum()} | {a[pick].sum() / steps[pick].sum():.4f} | {b[pick].sum() / steps[pick].sum():.4f} | "
              f"{(a[pick].sum() - b[pick].sum()) / steps[pick].sum():+.4f} |"
              for name, pick in [(f"is among the {most} words fitted", met), ("is not among them", ~met)] if pick.any()]
    reads = ""
    if counts:
        fewer = f" ({sum(t < most_read for t in threes)} of the writers have fewer short words and use fewer threes, {min(threes)} at the least)"
        reads = (f"Read 3, mean of {most_read} threes: a held-out word is read {most_read} times over, each time after three other short "
                 f"words of the writer (the first three are the words of read 3), and the row is the mean of the {most_read} scores, which is "
                 f"what a three picked at random is worth; r threes pooled: the first r readings' predictions are averaged at every token and "
                 f"the average is scored, which takes r passes of the model a token; pooled by word: the readings' probabilities of the whole "
                 f"word are averaged, which weights each reading at every token by how well it has predicted the word so far, for the same "
                 f"passes; fitted to those 3r: one vector fitted under the table "
                 f"prior to the words of those r threes, scored with no earlier words" + fewer * (min(threes) < most_read) + ".")
    turned = "; turned prior: the table prior's widths, on directions turned at random" * bool(args.turn)
    fitted = ("The words fitted are the widest of the writer's words of 2 to 12 letters, which is how the photo demo picks its words, and the "
              "words read are short ones." if args.widest else "The words fitted for 1 and 3 are the words read.")
    apart = (f" The held-out words come from one {args.apart} of a writer's pages and every word read or fitted from the writer's other "
             f"{args.apart}s." if args.apart else f" The held-out words come from one {args.beside} of a writer's pages and every word read or "
             f"fitted from the rest of that {args.beside}." if args.beside else "")
    where = "the no-writer vector" if args.centre == "null" else "the mean of the trained writers' vectors, at the length the model gives it,"
    note = [f"Writers the checkpoint never saw; every row scores the same {args.scored} held-out words of each. Read k: k of the writer's other "
            f"words earlier in the row. Fitted k: one new writer vector fitted to k of the writer's other words by {args.steps} steps of Adam at "
            f"{args.rate:g} from the no-writer vector, every other weight frozen, then scored with no earlier words. Table prior: the same words, "
            f"but the vector is {where} plus the directions in which the {len(known):,} trained writers differ, each weight under a unit "
            f"Gaussian in units of their spread there" + f" times {args.spread:g}" * (args.spread != 1) + f", fitted by {args.prior_steps} steps "
            f"of Adam at a rate falling from {args.prior_rate:g} to zero; round prior: the same total spread, equal in every direction{turned}. "
            f"{fitted}{apart} Another writer's: the mean over the words or vectors of {among - 1} other writers "
            f"of the same file. Other writers' words: a vector fitted to {most} words spread evenly over the other writers of the same file. "
            f"Distance: how far a fitted vector is from the no-writer vector, as the model sees both, in units of the trained writers' spread in "
            f"each direction; the trained writers' own vectors are {far(table[1:]):.1f} away.", reads,
            f"Nearest trained writer, by k: the vector, of the {len(known):,} trained, that gives the writer's k words the fewest "
            f"nats; in hindsight: the one that gives the held-out words themselves the fewest." * args.lookup,
            f"Style rank: where a writer's own words or vector stand, on the writer's {args.scored} held-out words taken together, among those "
            f"of {among - 1} other writers of the same file (1 is best, {(among + 1) / 2:g} is chance; the paper ranks one word at a time): "
            + "; ".join(f"{name} {r.mean():.2f}, first {np.mean(r == 1):.0%} of the time" for name, r in rank.items()) + "."]
    text = "\n".join(lines) + "\n\n" + " ".join(filter(None, note)) + "\n"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "newhand.md"), "w") as f:
        f.write(text)
    json.dump({"file": [P.name_of(paths[h["part"]]) for h in people], "moves": moves.tolist(), "own_words": own_words,
               "fitted_moves": fitted_moves, "distance": distance,
               "rank": {k: v.tolist() for k, v in rank.items()}, "nats": {k: v.tolist() for k, v in score.items()}},
              open(os.path.join(args.out, "newhand.json"), "w"))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    gain = lambda name: [mean(score["alone"]) - mean(score[name]), *np.quantile(boot(score["alone"]) - boot(score[name]), [0.025, 0.975])]
    for label, names, at, color in [("read earlier in the row", [f"read {k}" for k in after], list(after), "k"),
                                    ("fitted into a writer vector", [f"fitted {k}" for k in ks], ks, "C0"),
                                    ("fitted, round prior", [f"fitted {k}, round prior" for k in ks], ks, "0.6"),
                                    ("fitted, writer table as prior", [f"fitted {k}, table prior" for k in ks], ks, "C3"),
                                    ("the same, and 3 words read", [f"fitted {k}, table prior + read 3" for k in ks if k >= 3],
                                     [k for k in ks if k >= 3], "C2")]:
        g = np.array([gain(name) for name in names]).reshape(-1, 3)
        ax.errorbar(at, g[:, 0], np.abs([g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]]), color=color, marker="o", ms=4, lw=1.2, capsize=2, label=label)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("words by the new writer")
    ax.set_ylabel("gain over no writer (nats a pen move)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "newhand.png"), dpi=160)
    if args.show:
        pick = [b[j] for j in range(-(-args.show // len(block))) for b in block.values() if j < len(b)][:args.show]
        few = min(ks, key=lambda k: abs(k - 3))
        ink(model, ds, {w: people[w] for w in pick}, texts, bank, encode,
            {f"a writer vector fitted to {few} of their words": vectors[few],
             f"the same {few}, the writer table as prior": vectors[few, "table prior"],
             f"a writer vector fitted to {most} of their words, the same prior": vectors[most, "table prior"]},
            os.path.join(args.out, "newhand_ink.png"), args.seed)
    print(text)


if __name__ == "__main__":
    main()
