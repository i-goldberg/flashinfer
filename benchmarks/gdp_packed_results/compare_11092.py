"""Replay the same public gate patterns with #11092 off/on for packed dispatch.

The native correction registry stays enabled in both captures. Run from a
checkout with both patches applied, as described in README.md.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from compare import b, measure, scan
from compare_11021 import set_gates


def patterns(heads, suite):
    with Path(__file__).with_name("patterns.csv").open() as f:
        original = [(int(r["tokens"]), r["gate"]) for r in csv.DictReader(f)]
    gates = [g.replace("one:39", f"one:{heads - 1}") for t, g in original if t == 8192]
    assert len(gates) == 23
    if suite == "stress":
        if heads == 40:
            yield from original
            lengths = (13312, 21504)
        else:
            lengths = (8192, 16384, 32768, 65536)
        for t in lengths:
            for gate in gates:
                yield t, gate
    elif suite == "edges":
        for t in (8192, 16384, 32768, 65536) if heads == 40 else (32768, 65536):
            for n in (2, 3) if heads == 40 else (2, 3, 7, 8):
                for side in ("prefix", "suffix"):
                    yield t, f"{side}-{n}"
            yield t, "between"
            yield t, "last"
            if heads == 10 or t == 65536:
                for tag in (
                    "centers",
                    "shifted",
                    "split-heads",
                    "cross",
                    "early-30",
                    "early-32",
                    "early-34",
                ):
                    yield t, tag
        if heads == 40:
            for gate in gates:
                yield 65536, gate
    else:
        for t in (8192, 16384, 32768, 65536):
            for gate in (
                "fi",
                ".99",
                "mixed",
                "slow",
                ".9981",
                ".9982",
                f"one:{heads - 1}",
                "late",
                "first",
                "alternate",
            ):
                yield t, gate


def apply_pattern(d, tag, seed):
    g = d["g"]
    t = len(g)
    if tag.startswith(("prefix-", "suffix-")):
        count = int(tag[-1])
        rows = t * count // 8
        g[: rows if tag.startswith("prefix") else 0, -1] = 0.9999
        if tag.startswith("suffix"):
            g[-rows:, -1] = 0.9999
    elif tag.startswith("early-"):
        g[: t * int(tag[-2:]) // 100, -1] = 0.9999
    elif tag in ("centers", "shifted"):
        g[:, -1] = 0.9999
        for k in range(16):
            pos = (2 * k + 1) * t // 32 - 16
            if tag == "shifted":
                pos = (k + 1) * t // 16 - 32
            g[pos : pos + 32, -1] = 0.75
    elif tag in ("cross", "split-heads"):
        run = 3 if g.shape[1] == 10 else 6
        for k in range(run):
            cell = 7 + k
            col = -1 if tag == "cross" else -1 - k % 2
            g[t * cell // 16 : t * (cell + 1) // 16, col] = 0.9999
    elif tag in ("between", "last"):
        g[:, -1] = 0.9999
        if tag == "between":
            for k in range(8):
                pos = (t - 64) * k // 7
                g[pos : pos + 64, -1] = 0.75
    else:
        set_gates(d, tag, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, choices=(10, 40), required=True)
    parser.add_argument(
        "--suite", choices=("stress", "edges", "pilot"), default="stress"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed", type=int, default=65)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--block", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.profile = False
    device = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and (
        device.major,
        device.minor,
        device.multi_processor_count,
    ) == (10, 0, 152)
    print(device.name, torch.__version__, torch.version.cuda, flush=True)
    flush = torch.empty(384 * 1024**2, device="cuda", dtype=torch.uint8)
    failed = 0
    with args.out.open("w") as out:
        cases = list(patterns(args.heads, args.suite))
        for t, gate in cases:
            data = b.make_inputs([t], [0], args.heads, args.seed, "gfi")
            apply_pattern(data, gate, args.seed)
            kind = scan.schedule((0, t), args.heads, t)
            for row in measure(data, "pre", args, kind, flush):
                row.update(
                    name=f"H{args.heads}_L{t}",
                    heads=args.heads,
                    gate=gate,
                    seed=args.seed,
                    mode="pre",
                    route=kind or "stock",
                )
                failed += int(not row.get("passed", True))
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
            del data
    print(len(cases), "inputs,", failed, "failures")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
