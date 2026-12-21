"""Run the existing paired benchmark on a disjoint shard of the grid and decay suites."""

import argparse
import json
import itertools
from pathlib import Path

import torch

from compare import b, measure, prepare, scan, cake
from compare_11092 import patterns, apply_pattern


def cases(include):
    if "grid" in include or "full" in include or "adjacent" in include:
        work = list(
            b.workloads(
                "ABC", (10, 20, 40, 80), (8192, 16384, 32768, 65536), (0, 1, 4, 8, 15)
            )
        )
        assert len(work) == 88
        if "adjacent" in include:
            seen = {w["name"] for w in work}
            for w in b.set_cells("union+extras"):
                if w["name"] not in seen:
                    yield "adjacent", w, "gfi", "pre", 42
        if "grid" in include or "full" in include:
            for w, g, m in itertools.product(
                work, ("gfi", "gsat", "gmid", "gslow"), ("pre", "raw")
            ):
                if w["H"] in (10, 40) or "full" in include:
                    yield "grid", w, g, m, 42
    for suite in ("stress", "edges", "boundary"):
        if suite not in include:
            continue
        for heads in (40, 10):
            if suite == "boundary":
                if heads == 40:
                    extra = [(65536, f"begin-{p}") for p in range(21, 43)]
                    extra += [
                        (16384, f"burst:{n}:{seed}")
                        for n in (32, 56, 81, 116)
                        for seed in (117, 223, 371, 591, 1054)
                    ]
                    extra += [
                        (65536, f"slide-{p}")
                        for p in (0, 2, 4, 7, 12, 16, 23, 29, 33, 39, 50, 58, 67, 71)
                    ]
                else:
                    extra = [
                        (n, f"reset-{p}")
                        for n in (32768, 65536)
                        for p in (1, 5, 8, 15, 25, 32, 40, 50, 62, 75, 82, 93)
                    ]
                values = extra
            else:
                values = patterns(heads, suite)
            for t, gate in values:
                yield (
                    suite,
                    dict(name=f"H{heads}_L{t}", H=heads, lengths=[t], state=[0]),
                    gate,
                    "pre",
                    173 if suite == "boundary" else 65,
                )


def inputs(w, g, m, seed, suite):
    if suite in ("grid", "adjacent", "long"):
        return prepare(w, g, m, seed)
    d = prepare(w, "gfi", m, seed)
    t = w["lengths"][0]
    gate = d["g"][:, -1]
    if g.startswith("begin-"):
        gate[: t * int(g[6:]) // 100] = 0.9999
    elif g.startswith("slide-"):
        start = t * int(g[6:]) // 100
        gate[start : start + t * 28 // 100] = 0.9999
    elif g.startswith("reset-"):
        gate.fill_(0.9999)
        for k in range(16):
            start = t * (100 * k + int(g[6:])) // 1600
            gate[start : start + 32] = 0.75
    else:
        apply_pattern(d, g, seed)
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument(
        "--suites", nargs="+", default=["grid", "stress", "edges", "boundary"]
    )
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--second", action="store_true")
    args = p.parse_args()
    args.profile = False
    assert 0 <= args.shard < args.shards
    dev = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and (
        dev.major,
        dev.minor,
        dev.multi_processor_count,
    ) == (10, 0, 152)
    assert Path(cake.__file__).resolve().is_relative_to(Path.cwd().resolve())
    print(dev.name, torch.__version__, torch.version.cuda, flush=True)
    flush = torch.empty(384 * 1024**2, dtype=torch.uint8, device="cuda")
    batch = list(cases(args.suites))
    if "full" in args.suites:
        batch.append(
            (
                "long",
                dict(name="long_H10_L1048576", H=10, lengths=[1048576], state=[1]),
                "gslow",
                "pre",
                42,
            )
        )
    group = batch[args.shard :: args.shards]
    failed = 0
    with args.out.open("x") as out:
        for idx, (suite, w, g, m, seed) in enumerate(group):
            if idx % 20 == 0:
                print(idx, len(group), suite, w["name"], flush=True)
            if args.pilot:
                args.pairs, args.block, args.warmup = 12, 3, 5
            elif suite in ("grid", "adjacent", "long"):
                args.pairs, args.block, args.warmup = 28, 3, 5
            else:
                args.pairs, args.block, args.warmup = 30, 4, 10
            for number in [seed, 113] if args.second and suite == "grid" else [seed]:
                d = inputs(w, g, m, number, suite)
                cu = tuple(d["cu_seqlens_cpu"].tolist())
                kind = scan.schedule(cu, w["H"], cu[-1])
                for check in (
                    [True] if suite == "long" or number != seed else [False, True]
                ):
                    args.check = check
                    for row in measure(d, m, args, kind, flush):
                        row.update(
                            name=w["name"],
                            heads=w["H"],
                            gate=g,
                            seed=number,
                            mode=m,
                            route=kind or "stock",
                            suite=suite,
                            shard=args.shard,
                        )
                        failed += int(not row.get("passed", True))
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
                del d
    print(len(group), "inputs", failed, "failures", flush=True)
    if failed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
