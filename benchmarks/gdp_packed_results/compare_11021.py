"""Warm-cache H40 comparison using the 430 gate cases documented in PR #11021.

The policy transfer is a benchmark-only control. It uses the SM103 host
planner's exact descriptor tables, thresholds and flags. The split consumer
is its SM100 twin. Never load an SM103 binary onto SM100.
"""

import argparse
from contextlib import contextmanager, nullcontext
from functools import cache
import hashlib
import csv
import json
from pathlib import Path
import statistics as stats
from unittest.mock import patch

import torch

from compare import b, cake, scan
from flashinfer.cake_gdp_backend import _zx_probe, cake_jit as j
from flashinfer.jit import env as jit_env
from flashinfer.jit.core import gen_jit_spec
from oracle import errors, reference


def set_gates(d, label, seed):
    g = d["g"]
    t, h = g.shape
    # Recover x from fi = sigmoid(2-x) to preserve the benchmark's RNG order.
    x = 2.0 - torch.logit(g)
    slow = torch.sigmoid(6.0 - x)
    if label == "fi":
        return
    if label == "slow":
        g.copy_(slow)
    elif label == "mixed":
        g[:, ::2].copy_(slow[:, ::2])
    elif label == "half":
        g[:, ::2] = 0.9999
    elif label == "alternate":
        for k in range(8):
            g[t * k // 8 : t * (k + 1) // 8, k % 2] = 0.9999
    elif label in ("first", "late") or label.startswith("region:"):
        if label == "first":
            lo, hi = 0, 6
        elif label == "late":
            lo, hi = 2, 8
        else:
            lo, hi = map(int, label.split(":")[1:])
        g[t * lo // 8 : t * hi // 8, 0] = 0.9999
    elif label.startswith("one:"):
        g[:, int(label.split(":")[1])] = 0.9999
    elif label.startswith("smooth:"):
        g[:, 17] = torch.sigmoid(int(label.split(":")[1]) / 100 - 2 * x[:, 17])
    elif ":" in label:
        tag, num, s = label.split(":")
        num, s = int(num), int(s)
        target = g[:, 17]
        target.fill_(0.9999)
        gen = torch.Generator(device=g.device).manual_seed(s)
        if tag == "rare":
            target[torch.randperm(t, device=g.device, generator=gen)[:num]] = 0.5
        elif tag == "burst":
            start = torch.randint(t - 31, (num,), device=g.device, generator=gen)
            target[(start[:, None] + torch.arange(32, device=g.device)).flatten()] = (
                0.98
            )
        elif tag == "period":
            target[s::num] = 0.5
        elif tag == "gap":
            target[s : s + num] = 0.95
        elif tag == "island":
            target.fill_(0.95)
            target[s : s + num] = 0.9999
        else:
            raise ValueError(label)
    else:
        g.fill_(float(label))


def proxy_plan(t):
    a = j.prefill_v6_launch(
        (0, t),
        num_heads=40,
        num_householder=3,
        sm_count=152,
        arch="sm_103a",
        total_tokens=t,
        state_dtype="f32",
        pool=False,
        hybrid=True,
    )
    assert a.zx is not None and a.zx.q_end == t and a.zx.q_start == 0
    assert a.zx.name == j._ZX_PROGRAMS["sm_100a"][2 | j.ZX_MI]
    assert a.split and a.num_rows == 0 and a.grid <= 152
    twin = j._ZX_C_PROGRAMS[j.v6_route_builds("sm_100a", "f32", False)[True]]
    first = j.MODULES[a.name]
    second = j.MODULES[twin]
    assert first["launch"] == second["launch"]
    assert {k: v for k, v in first["build"].items() if k != "align"} == {
        k: v for k, v in second["build"].items() if k != "align"
    }
    return a._replace(name=twin, zx=a.zx._replace(ident=("transferred", t, a.zx.ident)))


# On SM103 the probe has a third choice for medium decay up to 14,336
# tokens. Build only that probe with its architecture guard retargeted.
# Keep its native launcher cache separate from both production graphs.
_proxy_launchers = {}


@cache
def proxy_probe():
    src = _zx_probe._SOURCE.read_text()
    guard = "#if __CUDA_ARCH__ == 1030"
    assert src.count(guard) == 1
    port = src.replace(guard, "#if __CUDA_ARCH__ == 1000")
    name = "gdp_sm103_policy_on_sm100_" + hashlib.sha256(port.encode()).hexdigest()[:16]
    folder = jit_env.FLASHINFER_GEN_SRC_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "probe.cu"
    path.write_text(port)
    return gen_jit_spec(
        name,
        [path],
        extra_cuda_cflags=[_zx_probe._GENCODE["sm_100a"]],
        use_fast_math=False,
    ).build_and_load()


@contextmanager
def transfer(plan):
    with (
        patch.object(j, "prefill_v6_launch", return_value=plan) as hooked,
        patch.object(j, "_V6_ZX_LAUNCHERS", _proxy_launchers),
        patch.object(_zx_probe, "_module", return_value=proxy_probe()) as probe,
    ):
        yield hooked
        assert probe.called


def run(t, label, args):
    d = b.make_inputs([t], [0], 40, args.seed, "gfi")
    set_gates(d, label, args.seed)
    kind = scan.schedule((0, t), 40, t)
    transferred = proxy_plan(t)
    regular = j.prefill_v6_launch(
        (0, t),
        num_heads=40,
        num_householder=3,
        sm_count=152,
        arch="sm_100a",
        total_tokens=t,
        hybrid=True,
    )
    assert regular.zx is None
    plans = {
        "stock": regular,
        "transferred": transferred,
        "packed": scan.plan((0, t), 40, kind)[0] if kind else regular,
    }
    graphs = {}
    live = {}
    for key in ("stock", "packed", "transferred", "cudnn"):
        y = d["q"].new_empty(t, 40, 64)
        f = torch.empty_like(d["initial_state"])
        live[key] = (y, f)
        call = b.make_call(d, "cudnn" if key == "cudnn" else "cake", y, f)
        ctx = transfer(transferred) if key == "transferred" else nullcontext()
        before = scan.plan.cache_info()
        with patch.object(cake, "_PACKED_SCAN", key == "packed"), ctx as hooked:
            graph = graphs[key] = b.capture(call, args)
            if key == "transferred":
                assert hooked.called
        assert (before != scan.plan.cache_info()) == (
            key == "packed" and kind is not None
        )
        y.fill_(float("nan"))
        f.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(y).all() and torch.isfinite(f).all()
    if kind is None:
        assert all(
            torch.equal(x, y)
            for x, y in zip(live["stock"], live["packed"], strict=True)
        )
    ref = reference(d)
    accuracy = {k: errors(pair, ref) for k, pair in live.items()}
    del ref
    ordered = list(graphs)
    blocks = {k: [] for k in ordered}
    hz = {k: [] for k in ordered}
    clock = b.sm_clock_reader()
    for r in range(args.pairs):
        order = ordered[r % 4 :] + ordered[: r % 4]
        for k in order if (r // 4) % 2 == 0 else order[::-1]:
            times, freq = b.time_block(graphs[k], 4, None, clock)
            blocks[k].append(stats.median(times))
            hz[k].append(freq)
    ratios = {}
    for x, y in (
        ("stock", "packed"),
        ("transferred", "packed"),
        ("stock", "transferred"),
        ("cudnn", "packed"),
    ):
        ratios[x + "_over_" + y] = b.ratio_stats(
            [p / q for p, q in zip(blocks[x], blocks[y], strict=True)]
        )
    return dict(
        t=t,
        gate=label,
        route=kind or "fallback",
        us={k: stats.median(v) for k, v in blocks.items()},
        fp32=accuracy,
        ratios=ratios,
        blocks=blocks,
        clocks=hz,
        workspace={
            k: (v.zx.cws_bytes + v.zx.tws_bytes if v.zx else 0)
            for k, v in plans.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--seed", type=int, default=65)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    p.add_argument("--active-only", action="store_true")
    args = p.parse_args()
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and (
        props.major,
        props.minor,
        props.multi_processor_count,
    ) == (10, 0, 152)
    print(props.name, torch.__version__, torch.version.cuda)
    with Path(__file__).with_name("patterns.csv").open() as f:
        cases = [(int(r["tokens"]), r["gate"]) for r in csv.DictReader(f)]
    assert len(cases) == len(set(cases)) == 430
    if args.active_only:
        cases = [(t, g) for t, g in cases if t in (8192, 16384, 32768)]
    start, step = args.shard
    with args.out.open("w") as log:
        for i, (t, gate) in enumerate(cases[start::step]):
            result = run(t, gate, args)
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            if i % 25 == 0:
                print(i, t, gate, result["us"], flush=True)
    print("complete", len(cases[start::step]))


if __name__ == "__main__":
    main()
