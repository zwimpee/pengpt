import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from saturate import P, Rig, parse

RATES = ("matrix_lr", "learning_rate", "embedding_lr")


def rate_of(opt, group):
    return "matrix_lr" if isinstance(opt, P.Muon) else "embedding_lr" if group is opt.param_groups[0] else "learning_rate"


def ramp(rig, pool, which, low, high, steps, seed):
    rig.fresh(seed)
    order, losses, start = np.random.default_rng(seed).permutation(len(pool)), [], None
    for k in range(steps):
        m = low * (high / low) ** (k / (steps - 1))
        losses.append(rig.step(pool[order[k % len(pool)]], lambda opt, group: m if which in ("all", rate_of(opt, group)) else 1.0))
        if k % 10 == 9:
            recent = torch.stack(losses[-10:]).float().mean().item()
            start = recent if start is None else start
            if not math.isfinite(recent) or recent > 1.3 * start:
                break
    return [v.item() for v in losses] + [float("nan")] * (steps - len(losses))


def smooth(losses, beta=0.9):
    out, mean = [], 0.0
    for k, v in enumerate(losses):
        if not math.isfinite(v):
            return out + [float("nan")] * (len(losses) - k)
        mean = beta * mean + (1 - beta) * v
        out.append(mean / (1 - beta ** (k + 1)))
    return out


def together(mults, curves):
    mean = np.where(np.isfinite(curves).all(0), curves.mean(0), np.nan)
    lowest = float(mults[int(np.nanargmin(mean))])
    return lowest / 10, lowest, mean


def alone(mults, curves):
    mean, n = np.where(np.isfinite(curves).all(0), curves.mean(0), np.nan), len(curves)
    k = int(np.nanargmin(mean))
    sure = n > 1 and mean[k] < -2 * curves[:, k].std(ddof=1) / n ** 0.5
    return float(mults[k] ** 0.5) if sure else 1.0, float(mults[k]), mean


def checks(rig, pool, steps):
    rig.fresh(0)
    rig.model.eval()
    with torch.inference_mode():
        first = rig.model(*pool[0])[1].item()
    rig.model.train()
    start = last = None
    for k in range(steps):
        last = rig.step(pool[0], lambda opt, group: min(1.0, (k + 1) / 20))
        start = last if start is None else start
    chance, start, last = math.log(rig.model.head.out_features), start.item(), last.item()
    print(f"loss before any step {first:.3f}; a uniform guess over {rig.model.head.out_features} tokens is {chance:.3f}"
          + ("" if abs(first - chance) < 0.05 * chance else "  <- these should agree"))
    print(f"one batch, {steps} steps: loss {start:.3f} -> {last:.3f}" + ("" if last < 0.8 * start else "  <- the model is not fitting a single batch"),
          flush=True)
    return dict(first=first, chance=chance, start=start, last=last)


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(result["ramps"]), figsize=(5.2 * len(result["ramps"]), 4.2), squeeze=False)
    for ax, (which, r) in zip(axes[0], result["ramps"].items()):
        for seed, curve in zip(result["seeds"], r["shown"]):
            ax.plot(r["mults"], curve, lw=0.9, alpha=0.6, label=f"seed {seed}")
        ax.plot(r["mults"], r["mean"], color="k", lw=2, label="mean")
        ax.axvline(1, color="#9aa7b1", ls="--", lw=1, label="the recipe's rate")
        ax.axvline(r["pick"], color="#c62828", lw=1.2, label=f"suggested x{r['pick']:.2g}")
        finite, mean = [v for curve in r["shown"] for v in curve if v is not None], [v for v in r["mean"] if v is not None]
        span = max(finite) - min(finite)
        ax.set_ylim(min(finite) - 0.05 * span, finite[0] + 0.1 * span if which == "all" else max(0.02, -4 * min(mean), 1.5 * mean[0], 1.5 * mean[-1]))
        ax.set_xscale("log")
        ax.set_xlabel("multiplier on " + ("every rate" if which == "all" else which))
        ax.set_ylabel("training loss, smoothed" if which == "all" else "loss less the loss of a run at the recipe's rates")
        if which != "all":
            ax.axhline(0, color="#9aa7b1", lw=0.8)
        base = ", ".join(f"{n} {result['base'][n]:.2g}" for n in (RATES if which == "all" else [which]))
        ax.set_title(f"{which}: recipe {base}", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    def more(p):
        p.add_argument("--which", type=str, default="all," + ",".join(RATES), help="the rates to ramp: all of them together, or one while the others hold")
        p.add_argument("--seeds", type=str, default="0,1,2")
        p.add_argument("--ramp", type=int, default=200, help="steps in one ramp")
        p.add_argument("--low", type=float, default=0.03)
        p.add_argument("--high", type=float, default=30.0)
        p.add_argument("--spread", type=float, default=10.0, help="one rate ramped alone goes from the recipe's down to 1/spread of it and up to spread times it")
        p.add_argument("--pool", type=int, default=48, help="batches drawn once and reused by every ramp")
        p.add_argument("--fit", type=int, default=150, help="steps on one batch, to check the model can fit it; 0 skips the checks")
        p.add_argument("--out", type=str, default="out/find_lr")

    args, data_cfg, model_cfg, train_cfg = parse("the loss as every learning rate is raised together from --low to --high times the recipe's, for "
                                                 "several seeds: pick from the plot, well below where the loss stops falling. Then one rate at a "
                                                 "time is moved away from the recipe's, down and up, and shown against a run that holds them all", more, argv)
    device = P.resolve_device(train_cfg.device)
    torch.set_float32_matmul_precision("high")
    os.makedirs(args.out, exist_ok=True)
    rig = Rig(P.create_datasets(data_cfg), model_cfg, train_cfg, device)
    pool = rig.pool(train_cfg.batch_size, args.pool)
    seeds = [int(s) for s in args.seeds.split(",")]
    mults = [args.low * (args.high / args.low) ** (k / (args.ramp - 1)) for k in range(args.ramp)]
    up = [args.spread ** (k / (args.ramp - 1)) for k in range(args.ramp)]
    result = dict(base={n: getattr(train_cfg, n) for n in RATES}, seeds=seeds, ramps={}, checks=checks(rig, pool, args.fit) if args.fit else None)
    whiches, plain = args.which.split(","), lambda rows: [[None if math.isnan(v) else v for v in row] for row in np.array(rows).tolist()]
    run = lambda which, low, high: np.array([smooth(ramp(rig, pool, which, low, high, args.ramp, seed)) for seed in seeds])
    held = run("none", 1, 1) if set(whiches) - {"all"} else None
    for which in whiches:
        if which == "all":
            x, shown = mults, run(which, args.low, args.high)
            pick, lowest, mean = together(x, shown)
        else:
            x = [1 / m for m in up[::-1]] + up
            shown = np.concatenate([(run(which, 1, 1 / up[-1]) - held)[:, ::-1], run(which, 1, up[-1]) - held], 1)
            pick, lowest, mean = alone(x, shown)
        result["ramps"][which] = dict(mults=x, shown=plain(shown), mean=plain([mean])[0], pick=pick, lowest=lowest)
        named = RATES if which == "all" else [which]
        print(f"{which}: {'loss lowest' if which == 'all' else 'furthest below the held run'} at x{lowest:.2g}, suggested x{pick:.2g} -> " + ", ".join(f"{n} {getattr(train_cfg, n) * pick:.2g}" for n in named),
              flush=True)
    scale = result["ramps"].get("all", {}).get("pick", 1.0)
    result["suggest"] = dict(together={n: getattr(train_cfg, n) * scale for n in RATES},
                             each={n: getattr(train_cfg, n) * result["ramps"][n]["pick"] for n in RATES if n in result["ramps"]})
    json.dump(result, open(os.path.join(args.out, "find_lr.json"), "w"))
    plot(result, os.path.join(args.out, "find_lr.png"))
    print(f"-> {args.out}/find_lr.json, {args.out}/find_lr.png")


if __name__ == "__main__":
    main()
