"""Validate exported ratios and derive equal-weight geomeans without a GPU."""

import csv
import math
from pathlib import Path
import statistics

root = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(r):
    return r["name"], r["gate"], r["mode"], r["seed"], r["cache"]


def summarize(label, rows):
    speeds = [float(x["speedup"]) for x in rows]
    print(
        label,
        len(rows),
        f"{statistics.geometric_mean(speeds):.5f}x",
        f"{sum(x < 1 for x in speeds)} losses",
        f"{sum(float(x['high95']) < 1 for x in rows)} upper bounds below 1",
    )


def timing(name, n):
    rows = read(root / (name + ".csv"))
    assert len(rows) == n and len(set(map(key, rows))) == n
    for row in rows:
        assert 0 < float(row["low95"]) <= float(row["speedup"]) <= float(row["high95"])
        assert min(float(row[c]) for c in ["base_us", "candidate_us"]) > 0
    blocks = [r for f in root.glob(f"{name}-blocks-H*.csv") for r in read(f)]
    current = name.startswith(("eight-", "combined-"))
    if current:
        assert blocks
    if blocks:
        lookup = {key(r): r for r in blocks}
        assert len(lookup) == len(blocks) == n
        for row in rows:
            b = lookup[key(row)]
            times = [
                list(map(float, b[k].split()))
                for k in ("base_block_us", "candidate_block_us")
            ]
            ratios = sorted(a / t for a, t in zip(*times, strict=True))
            m = int(row["paired_blocks"])
            assert len(ratios) == m
            if current:
                assert m == (30 if "-stress" in name or "-edge" in name else 28)
                for k in ("base_MHz", "candidate_MHz"):
                    freqs = [float(x) for x in b[k].split()]
                    assert len(freqs) == m
                    assert all(math.isfinite(x) and x > 0 for x in freqs)
                assert all(math.isfinite(x) and x > 0 for v in times for x in v)
            idx = max(0, int((m - 1.96 * math.sqrt(m)) / 2))
            for col, expected in [
                ("low95", ratios[idx]),
                ("high95", ratios[-1 - idx]),
                ("speedup", statistics.median(ratios)),
            ]:
                assert math.isclose(float(row[col]), expected, rel_tol=1e-6)
    summarize(name, rows)
    for h in sorted(set(int(r["heads"]) for r in rows)):
        summarize(f"  H{h}", [r for r in rows if int(r["heads"]) == h])


def accuracy(name, n):
    rows = read(root / (name + ".csv"))
    assert len(rows) == n
    for row in rows:
        assert row["passed"] == "True"
        for what in ("o", "S"):
            assert float(row[f"candidate_{what}_vs_fp32_rel"]) <= 1.5 * float(
                row[f"base_{what}_vs_fp32_rel"]
            )
    print(name, n, "passed")


if __name__ == "__main__":
    timing("prototype", 1408)
    timing("prototype-repeat", 1408)
    timing("pilot", 224)
    for seed in (42, 113):
        timing(f"prototype-ablation-{seed}", 240)
        accuracy(f"prototype-errors-{seed}", 705)
    accuracy("pilot-errors", 112)
    if (root / "main.csv").exists():
        for name in ("main", "repeat"):
            timing(name, 1408)
        for seed in (42, 113):
            accuracy(f"accuracy-{seed}", 705)
        timing("extended", 198)
        accuracy("extended-accuracy", 99)
    if (root / "merged-grid.csv").exists():
        timing("merged-grid", 1408)
        for seed in (42, 113):
            accuracy(f"merged-accuracy-{seed}", 705)

    if (root / "guarded-grid.csv").exists():
        timing("guarded-grid", 1408)
        timing("guarded-extended", 198)
        accuracy("guarded-extended-accuracy", 99)
        for seed in (42, 113):
            accuracy(f"guarded-accuracy-{seed}", 705)


def match(prefix, count, peer):
    rows = read(root / f"{prefix}.csv")
    raw = [r for f in root.glob(f"{prefix}-blocks-*.csv") for r in read(f)]
    err = read(root / f"{prefix}-accuracy.csv")

    def index(records):
        d = {(r["tokens"], r["gate"]): r for r in records}
        assert len(d) == len(records) == count
        return d

    patterns = {(r["tokens"], r["gate"]) for r in read(root / "patterns.csv")}
    assert len(patterns) == 430
    blocks = index(raw)
    assert index(rows).keys() == index(err).keys() == blocks.keys()
    if prefix == "h40":
        assert blocks.keys() == patterns
    if prefix == "h40-native":
        assert patterns.issubset(blocks)
    programs = ["stock", "packed", "cudnn"]
    pairs = [("stock", "packed"), ("cudnn", "packed")]
    if peer:
        programs.append(peer)
        pairs.extend([(peer, "packed"), ("stock", peer)])
        if peer == "followup":
            pairs.append(("cudnn", peer))
    print(prefix)
    for row in rows:
        b = blocks[row["tokens"], row["gate"]]
        x = {k: list(map(float, b[k + "_block_us"].split())) for k in programs}
        for p in programs:
            assert len(x[p]) == 30 and min(x[p]) > 0
            assert math.isclose(
                statistics.median(x[p]), float(row[p + "_us"]), rel_tol=1e-6
            )
        for a, z in pairs:
            k = a + "_over_" + z
            q = sorted(s / t for s, t in zip(x[a], x[z], strict=True))
            i = int((30 - 1.96 * math.sqrt(30)) / 2)
            for suffix, exp in (
                ("_lo", q[i]),
                ("_hi", q[-1 - i]),
                ("", statistics.median(q)),
            ):
                assert math.isclose(float(row[k + suffix]), exp, rel_tol=1e-6)
    active = [r for r in rows if r["route"] != "fallback"]
    assert len(active) == (92 if prefix == "h10-stress" else 200)
    groups = [
        ("all", rows),
        ("active", active),
        ("fallback", [r for r in rows if r["route"] == "fallback"]),
    ]
    groups.extend(
        (t, [r for r in active if r["tokens"] == t])
        for t in ("8192", "16384", "32768", "65536")
    )
    for name, group in groups:
        if not group:
            continue
        print(name, len(group), "cases")
        for a, z in pairs:
            k = a + "_over_" + z
            vals = [float(r[k]) for r in group]
            print(
                " ",
                k,
                f"{statistics.geometric_mean(vals):.5f}x",
                sum(v < 1 for v in vals),
                "losses",
            )
    for y in ("o", "S"):
        for k in ["packed", peer] if peer else ["packed"]:
            ratios = [
                float(r[k + "_" + y + "_rel"]) / float(r["stock_" + y + "_rel"])
                for r in err
            ]
            assert all(math.isfinite(q) for q in ratios)
            print(
                k,
                y,
                "worst relative L2 / stock",
                max(ratios),
                "above 1.5",
                sum(q > 1.5 for q in ratios),
            )
            if k == "packed":
                assert max(ratios) <= 1.5


if __name__ == "__main__" and (root / "h40.csv").exists():
    match("h40", 430, "transferred")
    if (root / "h10-stress.csv").exists():
        match("h10-stress", 92, None)
    if (root / "h40-native.csv").exists():
        match("h40-native", 476, "followup")


def check_combined(prefix, edge10, edge40):
    """Recompute both cache timings and match each input to a reference check."""
    for tag, n in (
        ("grid", 352),
        ("stress10", 92),
        ("stress40", 476),
        ("edge10", edge10),
        ("edge40", edge40),
    ):
        name = f"{prefix}-{tag}"
        timing(name, n * 2)
        accuracy(f"{name}-errors", n)
        keys = {key(row) for row in read(root / f"{name}.csv")}
        cases = read(root / f"{name}-errors.csv")
        assert keys == {key(dict(r, cache=c)) for r in cases for c in ("warm", "cold")}
        assert all(
            math.isfinite(float(v)) and float(v) >= 0
            for row in cases
            for k, v in row.items()
            if k.endswith(("_rel", "_max_abs"))
        )
    accuracy(f"{prefix}-grid-errors-113", 352)
    cases42 = read(root / f"{prefix}-grid-errors.csv")
    cases113 = read(root / f"{prefix}-grid-errors-113.csv")
    assert {r["seed"] for r in cases113} == {"113"}
    assert {r["seed"] for r in cases42} == {"42"}
    fields = ("name", "gate", "mode", "heads")
    assert {tuple(r[k] for k in fields) for r in cases42} == {
        tuple(r[k] for k in fields) for r in cases113
    }


if __name__ == "__main__":
    if (root / "eight-grid.csv").exists():
        check_combined("eight", 20, 47)
    if (root / "combined-grid.csv").exists():
        check_combined("combined", 34, 54)
    if (root / "combined-standalone.csv").exists():
        timing("combined-standalone", 1408)
        accuracy("combined-standalone-errors", 705)
        timing("combined-adjacent", 198)
        accuracy("combined-adjacent-errors", 99)
