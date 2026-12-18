import numpy as np
import pytest
import torch

from pengpt import (IGNORE_INDEX, DataConfig, ModelConfig, SampleParams, TrainConfig, attach_pen_deltas, build, create_datasets, evaluate,
                    fit, make_optimizers, style_rank, text_rank, train, unseen_score, write_paragraph)
from flat import BLOCK, PATCH, dense_mask, flex_mask
from strokes import save_strokes


def scrawl(rng, n=60):
    xy = np.cumsum(rng.normal(scale=0.008, size=(n, 2)) + [0.004, 0.0], axis=0)
    xy[:, 1] -= xy[:, 1].max()
    return [xy[:n // 2], xy[n // 2:]]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path, rng = str(tmp_path_factory.mktemp("ink") / "tiny.hand.parquet"), np.random.default_rng(0)
    texts = ["acorn", "bee", "cave", "noon", "rose", "sun", "wax", "zen"]
    save_strokes([{"id": f"w{k % 25}/{k}", "label": texts[k % 8], "writer": f"w{k % 25}", "strokes": scrawl(rng)} for k in range(400)],
                 path, 2e-3, "words")
    cfg = DataConfig(dataset=path, flat=True, grid=0.02, n_merges=16, max_words=12, max_seq_length=512, label_drop=0.2, holdout=0)
    return create_datasets(cfg)


def model_of(data, **kw):
    torch.manual_seed(0)
    model = build(fit(ModelConfig(**{**dict(n_layer=3, n_embd=32, n_head=2, pen_rotary=True, source_dropout=0.0, pen_pos_jitter=0), **kw}), data[0]))
    attach_pen_deltas(model, data[2])
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("proj.weight", "fc_out.weight")) or "head" in name:
                p.normal_(std=0.1)
    return model


def test_rows_are_full_and_only_ink_and_word_ends_are_targets(data):
    train_set, _, st = data
    X, C, Y, _ = train_set.batch(range(6))
    assert X.shape == Y.shape == (6, 512) and (X != st.PAD).float().mean() > 0.97
    aimed = Y != IGNORE_INDEX
    assert (Y[aimed] < st.PAD).logical_or(Y[aimed] == st.END).all()
    assert (Y[:, :-1][aimed[:, :-1]] == X[:, 1:][aimed[:, :-1]]).all()
    assert not aimed[(X == st.BOS) | (X == st.END)].any() and aimed[X == st.WORD].all()
    assert (C[:, 1:, 0] >= C[:, :-1, 0]).all() and C[:, :, 0].max() > 0
    assert (train_set.batch([3])[0] == X[3:4]).all()


def test_the_pen_starts_every_word_at_the_origin(data):
    train_set, _, st = data
    X, C, _, _ = (t[0].numpy() for t in train_set.batch([0]))
    words = np.split(np.arange(len(X)), np.flatnonzero(X == st.WORD))[1:-1]
    for at in words:
        at = at[:np.flatnonzero(X[at] == st.END)[0]]
        assert (C[at[0], 3:] == 0).all()
        assert (C[at[1:], 3:] == st.token_deltas()[X[at[1:]]].cumsum(0)).all()


@pytest.mark.parametrize("lookback", [0, 60, 200])
@pytest.mark.parametrize("dropped", [False, True])
def test_the_block_table_for_flex_agrees_with_the_rule_token_by_token(data, lookback, dropped):
    X, C, _, _ = data[0].batch(range(4))
    facts = dict(doc=C[..., 0], block=C[..., 1], pinned=X == data[2].BOS)
    facts["block"] = torch.where(torch.arange(512) // 100 == 1, 10_000, facts["block"])
    facts["doc"] = torch.where(facts["block"] == 10_000, facts["doc"][:, 100:101], facts["doc"]).cummax(1)[0]
    if dropped:
        facts["kept"] = torch.rand(X.shape, generator=torch.Generator().manual_seed(1)) > 0.02
    exact = dense_mask(*[dict(facts, order=torch.arange(512).expand(4, -1))] * 2, lookback)[:, 0]
    mask = flex_mask(facts, lookback)
    b, i, j = torch.arange(4)[:, None, None], torch.arange(512)[:, None], torch.arange(512)
    assert (mask.mask_mod(b, 0, i, j) == exact).all()
    tiles = exact.view(4, 4, BLOCK, 4, BLOCK)
    for count, where, must in ((mask.full_kv_num_blocks, mask.full_kv_indices, tiles.all(-1).all(2)), (mask.kv_num_blocks, mask.kv_indices, None)):
        listed = torch.zeros(4, 4, 4, dtype=torch.bool)
        for r in range(4):
            for q in range(4):
                listed[r, q, where[r, 0, q, :count[r, 0, q]].long()] = True
        if must is not None:
            assert (must | ~listed).all()
            full = listed
        else:
            assert (full | listed | ~tiles.any(-1).any(2)).all() and not (full & listed).any()


def test_unpinned_prompt_sees_both_ends_across_three_tiles():
    order = torch.arange(4 * BLOCK)[None]
    block = ((order >= 240) & (order < 436)).int()
    facts = dict(doc=torch.zeros_like(block), block=block, pinned=order == 0)
    timed = dict(facts, order=order)
    for lookback in (1, 64, 129, 130):
        dense = dense_mask(timed, timed, lookback)
        needed = dense.view(1, 1, 4, BLOCK, 4, BLOCK).any(-1).any(3)
        listed = flex_mask(facts, lookback).to_dense().bool()
        assert (listed | ~needed).all()


def test_compiled_wrapper_trims_context_before_building_masks(data, monkeypatch):
    dataset, _, st = data
    doc = dataset.document([("bee", st.encode_word(dataset.bank_points[0]))])
    X, C, Y, W = (t[None] for t in dataset.row([(doc, 0)], 512))
    n = 64 * ((len(doc[0]) + 63) // 64)
    assert n < C.size(1)
    model = model_of(data, lookback="0,40").eval()
    # Mask construction takes place outside the compiled function.
    monkeypatch.setattr(torch, "compile", lambda fn, mode: fn)
    with torch.no_grad():
        expected = model(X[:, :n], C[:, :n], Y[:, :n], W)
        actual = model.compiled()(X[:, :n], C, Y[:, :n], W)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


def test_flex_attention_gives_the_dense_answer(data):
    from torch.nn.attention.flex_attention import flex_attention
    X, C, _, _ = data[0].batch(range(2))
    model = model_of(data, lookback="0,60").eval()
    q, k, v = torch.randn(3, 2, 2, 512, 16).unbind(0)
    for flex, dense in zip(model.masks(X, C, flex=True), model.masks(X, C, flex=False)):
        want = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=dense)
        assert torch.allclose(flex_attention(q, k, v, block_mask=flex), want, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flex attention has a backward pass on CUDA only")
def test_flex_attention_gives_the_dense_gradients(data):
    X, C, Y, _ = (t.cuda() for t in data[0].batch(range(4)))
    grads = []
    for flex in (False, True):
        model = model_of(data, lookback="0,60", flex=flex).cuda()
        model.compiled()(X, C, Y)[1].backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    for name in grads[0]:
        assert (grads[0][name] - grads[1][name]).norm() <= 2e-3 * grads[0][name].norm() + 1e-6, name


def test_no_token_sees_another_document_or_a_later_target(data):
    X, C, Y, _ = data[0].batch([1])
    model = model_of(data, lookback="0,40,0").eval()
    base = model(X, C)[0]
    for at in (60, 200, 350):
        changed = X.clone()
        changed[0, at] = (X[0, at] + 1) % 8
        moved = ((model(changed, C)[0] - base).abs().amax(-1) > 1e-6)[0]
        same_doc, same_block = C[0, :, 0] == C[0, at, 0], (C[0, :, 1] == C[0, at, 1]) & (C[0, at, 1] > 0)
        assert moved[at] and not moved[~same_doc].any() and not moved[:at][~same_block[:at]].any()
        assert not (moved[:at] & (Y[0, :at] != IGNORE_INDEX)).any()


def test_letters_of_a_word_see_each_other_both_ways(data):
    X, C, _, _ = data[0].batch([0])
    at = torch.cat([torch.nonzero(C[0, :, 1] == b)[[0, -1]] for b in C[0, :, 1].unique()[1:] if (C[0, :, 1] == b).sum() > 2])[:2, 0]
    mask = model_of(data).eval().masks(X, C)[0][0, 0]
    assert mask[at[0], at[1]] and mask[at[1], at[0]]


@pytest.mark.parametrize("guidance", [1.0, 1.5])
def test_writing_with_a_cache_matches_the_whole_row(data, guidance):
    train_set, test, st = data
    model = model_of(data, lookback="0,50,0").eval()
    before = st.encode_word(test.bank_points[0])
    idx = torch.tensor([[st.BOS, *before, st.WORD, st.WORD]] * 2)
    context = torch.from_numpy(np.stack([test.encode_text(t) for t in ("bee sun acorn", "bee rose")]))
    with torch.no_grad():
        model.head.weight[st.END] += 0.3 * model.head.weight[:10].abs().mean(0)
    out = model.generate(idx, context, 120, do_sample=False, end_token=st.END, pad_token=st.PAD, source=torch.tensor([1, 2]), guidance=guidance)
    for row, text, source in zip(out, ("bee sun acorn", "bee rose"), (1, 2)):
        ink = [w[(w != st.WORD) & (w < st.PAD)].numpy() for w in np.split(row[1:], np.flatnonzero(row[1:] == st.WORD)) if ((w != st.WORD) & (w < st.PAD)).any()]
        scores = []
        for told in ([True, False] if guidance != 1 else [True]):
            made = train_set.document([(t if told else "", w) for t, w in zip(text.split(), ink)])
            X, C, Y, _ = (t[None] for t in train_set.row([(made, source)], len(made[0])))
            scores.append(model(X, C)[0][0][:, :st.vocab_size].log_softmax(-1)[Y[0] != IGNORE_INDEX])
        want = scores[0] if guidance == 1 else scores[1] + guidance * (scores[0] - scores[1])
        want[:, [st.PAD, st.WORD, st.BOS]] = -float("inf")
        made_up = np.concatenate([[*w, st.END] for w in ink])
        n = len(before) + 1
        finished = len(made_up) - (len(ink) < len(text.split()) or st.END not in row)
        assert finished > n + 20 and (want.argmax(-1).numpy()[n:finished] == made_up[n:finished]).all()


def test_every_extra_trains_and_every_weight_gets_a_gradient(data):
    X, C, Y, _ = data[0].batch(range(2))
    cfg = dict(key_drop=0.1, path_drop=0.1, dropout=0.1, smoothing=0.05, told_mlp=1, ahead=2, qk_norm=False, lookback="60,0", mup_base=16)
    model = model_of(data, **cfg)
    model(X, C, Y)[1].backward()
    unused = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert unused == []
    rates = {id(p): g["lr"] for opt in make_optimizers(model, TrainConfig()) for g in opt.param_groups for p in g["params"]}
    assert len(rates) == len(list(model.parameters())) and rates[id(model.head.weight)] == TrainConfig().learning_rate / 2


def test_flat_preset_is_opt_in(monkeypatch):
    import pengpt as P
    from tools.saturate import parse
    seen = []
    monkeypatch.setattr(P, "train_command", lambda args: seen.append(P.configs_from_args(args)))
    P.main(["train", "--preset", "cursive"])
    P.main(["train", "--preset", "flat"])
    assert not seen[0][0].flat and seen[0][1].arch == "pen"
    assert seen[1][0].flat and seen[1][2].out_dir == "out/flat"
    assert parse("timing", argv=["--preset", "flat"])[1:] == seen[1]
    with pytest.raises(SystemExit):
        parse("timing", argv=["--preset", "stream"])


def test_only_the_input_vocabulary_includes_prompts(data):
    model = model_of(data, ahead=2).eval()
    X, C, Y, _ = data[0].batch([1])
    V = data[2].vocab_size
    assert V <= X.max() < model.tok_emb.num_embeddings
    assert all(head.out_features == V for head in (model.head, *model.ahead))
    with torch.no_grad():
        logits, loss = model(X, C, Y)
    assert logits.size(-1) == V
    expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), Y.flatten(), ignore_index=IGNORE_INDEX)
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("arch", ["stream", "flat"])
def test_old_checkpoint_keeps_its_dataset_and_logits(data, tmp_path, arch):
    from dataclasses import asdict
    from flat import EXTRA, FlatTransformer
    from pengpt import load_for_sampling, save_checkpoint
    dataset, _, st = data
    model = FlatTransformer(fit(ModelConfig(n_layer=1, n_embd=32, ahead=1), dataset), st.vocab_size + EXTRA).eval()
    cfg = asdict(dataset.cfg)
    if arch == "stream":
        cfg["stream"] = cfg.pop("flat")
        model.cfg.arch = "stream"
    path = tmp_path / "old.pt"
    save_checkpoint(path, model, cfg, st.merges, sources=dataset.sources)
    loaded, restored, config, _ = load_for_sampling(path)
    assert config.flat and loaded.cfg.arch == "flat" and type(restored) is type(dataset)
    assert loaded.ahead[0].out_features == model.head.out_features == st.vocab_size + EXTRA
    X, C, _, _ = dataset.batch([1])
    with torch.no_grad():
        assert torch.equal(loaded.eval()(X, C)[0], model(X, C)[0])


def test_it_trains_scores_and_writes(data, tmp_path):
    cfg = DataConfig(**{**data[0].cfg.__dict__, "holdout": 5})
    train(cfg, ModelConfig(n_layer=2, n_embd=32, n_head=2, pen_rotary=True, lookback="64,0"),
          TrainConfig(steps=4, batch_size=2, eval_every=2, sample_every=4, print_every=2, warmup=2, device="cpu", average=0.9, out_dir=str(tmp_path)))
    from pengpt import load_for_sampling
    model, dataset, _, ckpt = load_for_sampling(str(tmp_path / "best.pt"))
    words = write_paragraph(model, dataset, "bee sun rose", SampleParams(max_tokens=40))
    assert len(words) == 3 and ckpt["data_config"]["flat"]
    _, test, _ = create_datasets(cfg, ckpt["merges"], ckpt["sources"])
    unseen = next(iter(test.unseen.values()))
    assert all(np.isfinite(unseen_score(model, unseen, "cpu"))) and np.isfinite(evaluate(model, test, "cpu")).all()
    assert 1 <= text_rank(model, test, "cpu", 8) <= 8 and style_rank(model, unseen, "cpu", n=2, prime=2, targets=4)
