"""Verify the paired GB200 measurements with the Python standard library."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
KEY = ("suite", "name", "heads", "gate", "mode", "seed")
EXPECTED = {
    "prior": (1312, 656),
    "base": (3078, 1540),
    "follow": (2176, 1440),
    "pilot": (2176, 1088),
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, values):
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def key(r):
    return tuple(r[k] for k in KEY)


def cell(r):
    return key(r) + (r["cache"],)


def export(source, label, dst):
    """Convert the four study.py shards to tables without rounding floats."""
    dst.mkdir(parents=True, exist_ok=False)
    timings, checks, blocks = [], [], []
    for i in range(4):
        with (source / f"{label}{i}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                assert r["shard"] == i
                common = {k: r[k] for k in KEY}
                if "cache" in r:
                    common.update(cache=r["cache"])
                    timings.append(
                        dict(
                            **common,
                            base_us=r["base_us"],
                            candidate_us=r["pr_us"],
                            speedup=r["speedup"],
                            low95=r["ci95"][0],
                            high95=r["ci95"][1],
                            plan=r["route"],
                            shard=i,
                        )
                    )
                    b = dict(common)
                    for item in ("blocks_us", "clock_MHz"):
                        for name, seq in zip(
                            ("base", "candidate"), r[item], strict=True
                        ):
                            b[f"{name}_{item}"] = json.dumps(seq, separators=(",", ":"))
                    blocks.append(b)
                else:
                    v = dict(common, passed=r["passed"])
                    for ref in ("fp32", "cudnn"):
                        for impl, values in r[ref].items():
                            for name, fields in values.items():
                                for field, value in fields.items():
                                    v[f"{ref}_{impl}_{name}_{field}"] = value
                    checks.append(v)
    assert (len(timings), len(checks)) == EXPECTED[label]
    for group in ("other",) if label == "prior" else ("grid", "other"):
        for name, data, sel in (
            ("timing", timings, cell),
            ("accuracy", checks, key),
        ):
            part = [r for r in data if (r["suite"] == "grid") == (group == "grid")]
            write(dst / f"{group}-{name}.csv", sorted(part, key=sel))
    losses = sorted(
        [r for r in timings if r["speedup"] < 1], key=lambda r: r["speedup"]
    )
    write(dst / "losses.csv", losses)
    blocks.sort(key=cell)
    for i in range(0, len(blocks), 240):
        write(dst / f"blocks-{i // 240:02}.csv", blocks[i : i + 240])


def stats(group):
    def gm(k):
        return statistics.geometric_mean(float(x[k]) for x in group)

    ratios = [float(x["speedup"]) for x in group]
    return (
        len(group),
        gm("base_us"),
        gm("candidate_us"),
        gm("speedup"),
        sum(x < 1 for x in ratios),
        sum(float(x["high95"]) < 1 for x in group),
        sum(x < 0.95 for x in ratios),
        min(ratios),
    )


def verify(path, label):
    groups = ("other",) if label == "prior" else ("grid", "other")
    data = [x for tag in groups for x in read(path / f"{tag}-timing.csv")]
    tests = [x for tag in groups for x in read(path / f"{tag}-accuracy.csv")]
    assert (len(data), len(tests)) == EXPECTED[label]
    blocks = [x for f in sorted(path.glob("blocks-*.csv")) for x in read(f)]
    lookup = {cell(r): r for r in blocks}
    assert len(lookup) == len(blocks) == len(data) == len(set(map(cell, data)))
    for r in data:
        row = lookup[cell(r)]
        n = 12 if label == "pilot" else 28 if r["suite"] in ("grid", "adjacent") else 30
        base, pr = [
            json.loads(row[f"{side}_blocks_us"]) for side in ("base", "candidate")
        ]
        assert len(base) == len(pr) == n
        assert all(x > 0 and math.isfinite(x) for x in base + pr)
        for side in ("base", "candidate"):
            clocks = json.loads(row[f"{side}_clock_MHz"])
            assert len(clocks) == n and all(
                x is None or math.isfinite(x) and x > 0 for x in clocks
            )
            x = float(r[f"{side}_us"])
            assert x > 0 and math.isfinite(x)
        ratios = sorted(b / p for b, p in zip(base, pr, strict=True))
        i = max(0, int((n - 1.96 * math.sqrt(n)) / 2))
        assert statistics.median(ratios) == float(r["speedup"])
        assert ratios[i] == float(r["low95"]) and ratios[-i - 1] == float(r["high95"])
    slower = [r for r in data if float(r["speedup"]) < 1]
    assert sorted(slower, key=cell) == sorted(read(path / "losses.csv"), key=cell)
    assert len(set(map(key, tests))) == len(tests)
    assert set(lookup) == {
        key(r) + (c,)
        for r in tests
        if r["seed"] != "113" and r["suite"] != "long"
        for c in ("warm", "cold")
    }
    for r in tests:
        assert r["passed"] == "True"
        assert all(
            math.isfinite(float(v)) and float(v) >= 0
            for k, v in r.items()
            if k.startswith(("fp32_", "cudnn_"))
        )
        for out in ("o", "S"):
            assert float(r[f"fp32_pr_{out}_rel"]) <= 1.5 * float(
                r[f"fp32_base_{out}_rel"]
            )
    return data, tests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", choices=EXPECTED)
    p.add_argument(
        "--intermediate",
        action="store_true",
        help="Check the first full rerun before the last H40 changes.",
    )
    p.add_argument(
        "--source", type=Path, help="New study.py result directory to export and verify"
    )
    args = p.parse_args()
    labels = ["base", "follow"] if args.intermediate else list(EXPECTED)
    for label in [args.label] if args.label else labels:
        if args.source:
            path = args.source / label
            export(args.source, label, path)
        else:
            path = (ROOT / "intermediate" if args.intermediate else ROOT) / label
        data, tests = verify(path, label)
        print(label, len(data), "pairs of timings,", len(tests), "accuracy checks")
        for h in ("10", "20", "40", "80", "10+40"):
            v = [r for r in data if r["suite"] == "grid" and r["heads"] in h.split("+")]
            if v:
                n, _, _, gm, losses, clear, _, worst = stats(v)
                print(
                    f"H{h} {n} cells {gm:.6f}x, {losses} losses, {clear} upper bounds below 1, worst {worst:.5f}x"
                )


if __name__ == "__main__":
    main()
