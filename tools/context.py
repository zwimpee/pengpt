import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pengpt as P


@torch.inference_mode()
def costs(model, items, pad, device, size=8):
    out = []
    for k in range(0, len(items), size):
        X, C, Y, W = (t.to(device) for t in P.trim(tuple(torch.stack(t) for t in zip(*items[k:k + size])), pad))
        out += F.cross_entropy(model(X, C, source=W)[0].float().transpose(1, 2), Y, ignore_index=P.IGNORE_INDEX, reduction="none").sum(1).tolist()
    return out


def score(path, ks, n, bend, device):
    model, _, cfg, ckpt = P.load_for_sampling(path, device)
    _, test, st = P.create_datasets(cfg, ckpt["merges"], ckpt["sources"])
    hand, rows, moves, texts = replace(cfg, augment=bend), {k: {} for k in ks}, {}, []
    for i in test.indices[:n]:
        rng = np.random.default_rng([cfg.seed, int(i)])
        before, how = rng.choice(test.indices[test.indices != i], max(ks), replace=False), P.bend(hand, rng)
        bent = {int(j): P.augment(test.bank_points[j], hand, rng, False, how) for j in [*before, i]}
        tokens = {j: st.encode_word(p) for j, p in bent.items()}
        moves[int(i)] = st.moves(bent[int(i)])
        texts.append(test.bank_texts[i])
        for k in ks:
            item = test.primed([int(j) for j in before[:k]], int(i), tokens.get)
            if item is not None:
                rows[k][int(i)] = item
    model.eval()
    out = {}
    for k in ks:
        fits = [i for i in rows[k] if i in rows[ks[0]]]
        if len(fits) < 0.5 * len(moves):
            continue
        with_k, alone = (costs(model, [r[i] for i in fits], st.PAD, device) for r in (rows[k], rows[ks[0]]))
        total = sum(moves[i] for i in fits)
        out[k] = dict(score=sum(with_k) / total, alone=sum(alone) / total, n=len(fits))
    return out, texts


def plot(results, path, bend):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for name, r in results.items():
        ks = sorted(int(k) for k in r)
        axes[0].plot(ks, [r[k]["score"] for k in ks], marker="o", label=name)
        axes[1].plot(ks, [r[k]["score"] - r[k]["alone"] for k in ks], marker="o", label=name)
    for ax, label in zip(axes, ("nats per pen move, lower is better", "change from the same words alone")):
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("words by the same hand already on the page")
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    axes[1].axhline(0, color="#9aa7b1", lw=0.8)
    fig.suptitle(f"held-out words, each page given one bend of its own (x{bend:g} the training bends)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="how much a model gains from words already written in the same hand: held-out words scored alone and "
                                            "after 1, 3, 10... others, every word on a page bent the same way, so the hand can only be read "
                                            "from the page")
    p.add_argument("--checkpoints", type=str, required=True, help="name=path, separated by commas")
    p.add_argument("--ks", type=str, default="0,1,3,10,30")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--bend", type=float, default=1.0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out", type=str, default="out/context")
    args = p.parse_args()
    device, ks, results, words = P.resolve_device(args.device), [int(k) for k in args.ks.split(",")], {}, None
    os.makedirs(args.out, exist_ok=True)
    for spec in args.checkpoints.split(","):
        name, path = spec.split("=")
        results[name], texts = score(path, ks, args.n, args.bend, device)
        assert words in (None, texts), "the checkpoints hold out different words"
        words = texts
        print(f"{name:<14}" + "  ".join(f"after {k}: {r['score']:.4f} ({r['score'] - r['alone']:+.4f}, {r['n']} words)" for k, r in results[name].items()),
              flush=True)
    json.dump(results, open(os.path.join(args.out, "context.json"), "w"), indent=1)
    plot(results, os.path.join(args.out, "context.png"), args.bend)
    print(f"-> {args.out}/context.json, {args.out}/context.png")


if __name__ == "__main__":
    main()
