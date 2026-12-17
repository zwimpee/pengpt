import json
import os
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from find_lr import ramp, smooth, together
from saturate import P, Rig, free, parse


@torch.inference_mode()
def read(rig, batch):
    rig.model.eval()
    logits = rig.model(*batch[:2])[0].float()
    rig.model.train()
    return logits


def moved(rig, batch, steps):
    rig.fresh(0)
    before = read(rig, batch)
    for _ in range(steps):
        rig.step(batch)
    return (read(rig, batch) - before).square().mean().sqrt().item()


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    for on, style in ((False, "--"), (True, "-")):
        rows = [r for r in result["rows"] if r["mup"] == on]
        name = "head rate scaled by 1/width" if on else "one rate at every width"
        axes[0].plot([r["width"] for r in rows], [r["moved"] for r in rows], style, marker="o", label=name)
        axes[1].plot([r["width"] for r in rows], [r["lowest"] for r in rows], style, marker="o", label=name)
        for r in rows if on else []:
            axes[2].plot(result["mults"], r["curve"], label=f"{r['width']} wide")
    for ax, label in zip(axes[:2], (f"how far the logits move in {result['steps']} steps", "multiplier where the loss is lowest")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("width")
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("multiplier on every rate, head rate scaled by 1/width")
    axes[2].set_ylabel("training loss, smoothed")
    axes[2].legend(fontsize=8)
    fig.suptitle("a rate picked on a narrow model carries to a wide one when these lines are flat and the curves' low points line up", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    def more(p):
        p.add_argument("--widths", type=str, default="96,192,384")
        p.add_argument("--head_dim", type=int, default=48, help="the size of one attention head, held as the model widens")
        p.add_argument("--base", type=int, default=0, help="the width the recipe's rates were chosen at; default the narrowest")
        p.add_argument("--moves", type=int, default=8, help="steps before the logits are read again")
        p.add_argument("--ramp", type=int, default=150)
        p.add_argument("--low", type=float, default=0.03)
        p.add_argument("--high", type=float, default=100.0)
        p.add_argument("--seeds", type=str, default="0")
        p.add_argument("--pool", type=int, default=32)
        p.add_argument("--out", type=str, default="out/widths")

    args, data_cfg, model_cfg, train_cfg = parse("does a learning rate picked on a narrow model carry to a wide one? Each width takes a few steps at "
                                                 "the recipe's rates, then every rate is ramped; once with one head rate for all widths and once "
                                                 "with the head rate scaled by base/width", more, argv)
    device, widths, seeds = P.resolve_device(train_cfg.device), [int(w) for w in args.widths.split(",")], [int(s) for s in args.seeds.split(",")]
    torch.set_float32_matmul_precision("high")
    os.makedirs(args.out, exist_ok=True)
    data, base = P.create_datasets(data_cfg), args.base or widths[0]
    mults = [args.low * (args.high / args.low) ** (k / (args.ramp - 1)) for k in range(args.ramp)]
    result, pool = dict(mults=mults, steps=args.moves, base=base, rows=[]), None
    for width in widths:
        for mup in (False, True):
            if hasattr(torch, "compiler"):
                torch.compiler.reset()
            rig = Rig(data, replace(model_cfg, n_embd=width, n_head=width // args.head_dim, mup_base=base if mup else 0), train_cfg, device)
            pool = pool or rig.pool(train_cfg.batch_size, args.pool)
            shift = moved(rig, pool[0], args.moves)
            _, lowest, mean = together(mults, np.array([smooth(ramp(rig, pool, "all", args.low, args.high, args.ramp, seed)) for seed in seeds]))
            result["rows"].append(dict(width=width, mup=mup, moved=shift, lowest=lowest, curve=[None if np.isnan(v) else v for v in mean.tolist()]))
            print(f"{width:>5} wide, {'head rate x ' + format(base / width, '.2g') if mup else 'one head rate    '}: logits move {shift:.3f} in "
                  f"{args.moves} steps, loss lowest at x{lowest:.2g}", flush=True)
            free(rig)
    json.dump(result, open(os.path.join(args.out, "widths.json"), "w"))
    plot(result, os.path.join(args.out, "widths.png"))
    print(f"-> {args.out}/widths.json, {args.out}/widths.png")


if __name__ == "__main__":
    main()
