import argparse
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pengpt as P


def parse(description, more=lambda p: None, argv=None):
    import utils
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--preset", type=str, default="", help="a recipe from utils.PRESETS; explicit flags override it")
    P.add_config_args(p)
    more(p)
    p.set_defaults(**utils.PRESETS.get(p.parse_known_args(argv)[0].preset, {}))
    args = p.parse_args(argv)
    return (args, *P.configs_from_args(args))


class Rig:

    def __init__(self, data, model_cfg, train_cfg, device):
        self.train, self.test, self.tok = data
        self.cfg, self.device, self.model_cfg = train_cfg, device, P.fit(copy.copy(model_cfg), self.train)
        torch.manual_seed(self.train.cfg.seed + train_cfg.train_seed)
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = P.build(self.model_cfg).to(device)
        P.attach_pen_deltas(self.model, self.tok)
        compiled = getattr(self.model, "compiled", lambda mode: torch.compile(self.model, mode=mode))
        self.step_model = compiled(None) if train_cfg.compile and device != "cpu" else self.model
        self.mixed, self.echo = train_cfg.mixed and P.has_bf16(device), None
        self.fresh()

    def fresh(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                self.model.load_state_dict(P.build(self.model_cfg).state_dict())
            P.attach_pen_deltas(self.model, self.tok)
        self.opts, self.steps = P.make_optimizers(self.model, self.cfg), 0

    def step(self, batch, scale=None):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.mixed):
            _, loss = self.step_model(*batch)
        self.model.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        for opt in self.opts:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * (scale(opt, group) if scale else 1.0)
                if isinstance(opt, P.Muon):
                    group["momentum"] = 0.85 + 0.10 * min(1.0, self.steps / 300)
            opt.step()
        self.steps += 1
        return loss.detach()

    def batches(self, rows, workers=1, echo=0, seed=0):
        made = P.infinite_batches(self.train, rows, seed=seed, tokens=self.cfg.batch_tokens, workers=workers, step=self.cfg.pad)
        self.echo = P.Echo(made, echo, seed) if echo else None
        made = self.echo or made
        return P.feed(made, self.device) if self.device == "cuda" else ([t.to(self.device) for t in batch] for batch in made)

    def pool(self, rows, n, seed=0):
        source = self.batches(rows, seed=seed)
        return [next(source) for _ in range(n)]


class Watch:

    def __init__(self, every=1.0):
        self.rows, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self.run, args=(every,), daemon=True)

    def run(self, every):
        ask = ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"]
        while not self.stop.is_set():
            try:
                self.rows.append([float(v) for v in subprocess.run(ask, capture_output=True, text=True).stdout.split("\n")[0].split(",")])
            except (OSError, ValueError):
                return
            self.stop.wait(every)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *error):
        self.stop.set()
        self.thread.join()

    def mean(self):
        return [sum(col) / len(col) for col in zip(*self.rows)] if self.rows else [None] * 3


def measure(rig, source, steps, warm):
    cuda, pad, seen, n, wait, work, kept = rig.device == "cuda", rig.tok.PAD, set(), 0, 0.0, 0.0, []
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    new, given = (rig.echo.new, rig.echo.given) if rig.echo else (0, 0)
    with Watch() as watch:
        while len(kept) < steps:
            t0 = time.perf_counter()
            batch = next(source)
            t1 = time.perf_counter()
            rig.step(batch)
            sync()
            n, on = n + 1, batch[0].shape in seen and n >= warm
            seen.add(batch[0].shape)
            if not on:
                watch.rows.clear()
                new, given = (rig.echo.new, rig.echo.given) if rig.echo else (0, 0)
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                continue
            wait, work = wait + t1 - t0, work + time.perf_counter() - t1
            kept.append(((batch[0] != pad).sum(), (batch[2] != P.IGNORE_INDEX).sum(), len(batch[0])))
    tokens, aimed, rows = (sum(int(v) for v in col) for col in zip(*kept))
    used, watts, _ = watch.mean()
    return dict(tokens_s=tokens / (wait + work), aimed_s=aimed / (wait + work), rows_s=rows / (wait + work), ms_step=1000 * (wait + work) / steps,
                wait=wait / (wait + work), gpu=used, watts=watts, gb=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None,
                fresh=(rig.echo.new - new) / max(1, rig.echo.given - given) if rig.echo else 1.0)


def out_of_memory(error):
    return isinstance(error, getattr(torch, "OutOfMemoryError", ())) or "out of memory" in str(error).lower()


def free(*things):
    import gc
    del things
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def line(arm):
    show = lambda v, form: "  n/a" if v is None else format(v, form)
    return (f"{arm['name']:<62} {arm['tokens_s'] / 1e3:>8,.0f}k tokens/s {arm['ms_step']:>7.1f} ms/step  waiting for data {100 * arm['wait']:>4.1f}%  "
            f"GPU {show(arm['gpu'], '4.0f')}%  {show(arm['watts'], '4.0f')} W  {show(arm['gb'], '4.1f')} GB  fresh batches {100 * arm['fresh']:>3.0f}%")


def plot(arms, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [a for a in arms if "tokens_s" in a]
    fig, ax = plt.subplots(figsize=(11, 0.36 * len(arms) + 1.4))
    colors = ["#9aa7b1" if a["kind"] == "GPU alone" else "#1a237e" for a in arms]
    ax.barh(range(len(arms)), [a["tokens_s"] / 1e3 for a in arms], color=colors)
    for k, a in enumerate(arms):
        note = f"{a['tokens_s'] / 1e3:,.0f}k" + (f", waits {100 * a['wait']:.0f}%" if a["kind"] != "GPU alone" else "")
        ax.text(a["tokens_s"] / 1e3, k, "  " + note + (f", {a['watts']:.0f} W" if a["watts"] else ""), va="center", fontsize=8)
    ax.set_yticks(range(len(arms)), [a["name"] for a in arms], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("thousand tokens a second (grey: the GPU fed from memory, blue: with the real loader)")
    ax.set_title(title, fontsize=10)
    ax.margins(x=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    def more(p):
        p.add_argument("--rows", type=str, default="", help="batch sizes to try, smallest first; stops at the first that runs out of memory "
                                                            "or adds under 5%%. Default: the batch size, twice and four times it")
        p.add_argument("--lengths", type=str, default="", help="row lengths to try (the stream model only)")
        p.add_argument("--attention", type=str, default="flex,dense", help="the stream model only")
        p.add_argument("--precision", type=str, default="mixed,full", help="mixed is bf16 in the model and in Muon; full is float32 in both")
        p.add_argument("--workers", type=str, default="", help="loader processes to try; default 1 and the number of CPUs")
        p.add_argument("--echoes", type=str, default="0,64", help="replay buffers to try, in batches; 0 is none")
        p.add_argument("--quick", action="store_true", help="time the recipe as given and nothing else")
        p.add_argument("--measure", type=int, default=30)
        p.add_argument("--warm", type=int, default=8)
        p.add_argument("--out", type=str, default="out/saturate")

    args, data_cfg, model_cfg, train_cfg = parse("how many tokens a second this machine trains, and what holds it back: the GPU fed from memory "
                                                 "at each batch size, attention and precision, then the best of those with the real loader", more, argv)
    device = P.resolve_device(train_cfg.device)
    torch.set_float32_matmul_precision("high")
    os.makedirs(args.out, exist_ok=True)
    numbers = lambda text, default: [int(v) for v in text.split(",")] if text else default
    stream, cuda = data_cfg.stream, device == "cuda"
    rows = numbers(args.rows, [train_cfg.batch_size * k for k in (1, 2, 4)])
    lengths = numbers(args.lengths, [data_cfg.max_seq_length]) if stream else [data_cfg.max_seq_length]
    kinds = [(a == "flex", p == "mixed") for a in (args.attention.split(",") if stream and cuda else ["flash"])
             for p in (args.precision.split(",") if cuda else ["full"])]
    data = P.create_datasets(data_cfg)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    workers, echoes = numbers(args.workers, sorted({1, cpus})), numbers(args.echoes, [0])
    if args.quick:
        rows, lengths, kinds = [train_cfg.batch_size], [data_cfg.max_seq_length], [(model_cfg.flex and stream, train_cfg.mixed and cuda)]
        workers, echoes = [train_cfg.loader_workers], [train_cfg.echo]
    name = torch.cuda.get_device_name(0) if cuda else device
    print(f"{name}, {cpus} CPUs, torch {torch.__version__}; {'stream' if stream else model_cfg.arch} model, {model_cfg.n_layer} layers, "
          f"{model_cfg.n_embd} wide", flush=True)
    arms, best = [], None

    def run(kind, length, flex, mixed, n, rig=None, workers=0, echo=0):
        label = f"{'flex' if flex else 'dense' if stream else 'flash'}, {'bf16' if mixed else 'float32'}, {n} x {length}"
        label = f"{kind}: {label}" + (f", {workers} workers" + (f", replay {echo}" if echo else "") if workers else "")
        arm = dict(name=label, kind=kind, rows=n, length=length, flex=flex, mixed=mixed, workers=workers, echo=echo)
        try:
            if rig is None:
                if hasattr(torch, "compiler"):
                    torch.compiler.reset()
                train = copy.copy(data[0])
                train.cfg = replace(train.cfg, max_seq_length=length)
                rig = Rig((train, data[1], data[2]), replace(model_cfg, flex=flex), replace(train_cfg, mixed=mixed, muon_half=mixed and train_cfg.muon_half), device)
            t0 = time.time()
            source = rig.batches(n, workers, echo) if workers else None
            held = None if workers else rig.pool(n, 8)
            cycle = source or (held[k % len(held)] for k in range(10 ** 9))
            arm.update(measure(rig, cycle, args.measure, args.warm), seconds=time.time() - t0)
            print(line(arm), flush=True)
        except Exception as error:
            arm["error"] = "out of memory" if out_of_memory(error) else f"{type(error).__name__}: {str(error).strip().splitlines()[-1][:200]}"
            print(f"{label:<62} {arm['error']}", flush=True)
            rig = None
        arms.append(arm)
        return arm, rig

    for length in lengths:
        first, kept = [], None
        for flex, mixed in kinds:
            arm, rig = run("GPU alone", length, flex, mixed, rows[0])
            if "tokens_s" in arm and (not first or arm["tokens_s"] > max(a["tokens_s"] for a, _ in first)):
                free(kept)
                kept = rig
            first.append((arm, rig))
        first = [a for a, _ in first if "tokens_s" in a]
        if not first:
            continue
        top = max(first, key=lambda a: a["tokens_s"])
        for n in rows[1:]:
            arm, rig = run("GPU alone", length, top["flex"], top["mixed"], n)
            if "tokens_s" not in arm or arm["tokens_s"] < 1.05 * top["tokens_s"]:
                free(rig)
                break
            free(kept)
            top, kept = arm, rig
        if best is None or top["tokens_s"] > best[0]["tokens_s"]:
            free(best and best[1])
            best = (top, kept)
        else:
            free(kept)
    if best is None:
        raise SystemExit("no arm ran")
    top, rig = best
    fed = []
    for n in workers:
        for echo in echoes:
            arm, _ = run("with the loader", top["length"], top["flex"], top["mixed"], top["rows"], rig, n, echo)
            fed += [arm] if "tokens_s" in arm else []
    pick = dict(batch_size=top["rows"], max_seq_length=top["length"], flex=top["flex"], mixed=top["mixed"], ceiling=top["tokens_s"])
    if fed:
        fastest = max(a["tokens_s"] for a in fed)
        plain = [a for a in fed if not a["echo"] and a["tokens_s"] >= 0.95 * fastest]
        chosen = max(plain or fed, key=lambda a: a["tokens_s"])
        pick.update(loader_workers=chosen["workers"], echo=chosen["echo"], tokens_s=chosen["tokens_s"], aimed_s=chosen["aimed_s"],
                    rows_s=chosen["rows_s"], ms_step=chosen["ms_step"], wait=chosen["wait"])
        print(f"\npick: batch {pick['batch_size']} x {pick['max_seq_length']}, {'flex' if pick['flex'] else 'dense' if stream else 'flash'} attention, "
              f"{'bf16' if pick['mixed'] else 'float32'}, {pick['loader_workers']} loader workers, replay {pick['echo']}: "
              f"{pick['tokens_s'] / 1e3:,.0f}k tokens/s, {100 * pick['tokens_s'] / pick['ceiling']:.0f}% of what the GPU can take")
    json.dump(dict(machine=dict(gpu=name, cpus=cpus, torch=torch.__version__), arms=arms, pick=pick), open(os.path.join(args.out, "saturate.json"), "w"),
              indent=1)
    plot(arms, os.path.join(args.out, "saturate.png"), f"{name}, {cpus} CPUs: {'stream' if stream else model_cfg.arch} model, "
                                                       f"{model_cfg.n_layer} layers, {model_cfg.n_embd} wide")
    print(f"-> {args.out}/saturate.json, {args.out}/saturate.png")


if __name__ == "__main__":
    main()
