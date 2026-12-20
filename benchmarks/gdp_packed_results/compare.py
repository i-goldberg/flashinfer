"""Compare both Cake schedules with the unmodified bench_gdp_prefill.py helpers.

Run from the FlashInfer checkout. The flag is changed only while capturing
one side on the host. Timed GPU replays never execute the Python wrapper.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import torch

from oracle import errors, passes, reference

root = Path.cwd()
sys.path.insert(0, str(root))
from flashinfer import cake_gdp_backend as cake
from flashinfer.cake_gdp_backend import _packed_scan as scan

spec = importlib.util.spec_from_file_location(
    "gdp", root / "benchmarks/bench_gdp_prefill.py"
)
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def prepare(w, gate, mode, seed):
    data = b.make_inputs(w["lengths"], w["state"], w["H"], seed, gate)
    if mode == "raw":
        rng = torch.Generator(device="cuda").manual_seed(seed + 991)
        for name in ("q", "k"):
            data[name] = torch.randn(
                data[name].shape, device="cuda", generator=rng, dtype=torch.bfloat16
            )
    return data


def measure(data, mode, args, expected, flush):
    t, h, _ = data["q"].shape
    n = len(data["cu_seqlens"]) - 1
    ref = reference(data, mode == "raw") if args.check else None
    outputs, graphs = {}, []
    clocks = b.sm_clock_reader()
    for impl in ("base", "pr", "cudnn") if args.check else ("base", "pr"):
        y, f = outputs[impl] = (
            data["q"].new_empty(t, h, 64),
            torch.empty(n, h, 64, 128, device="cuda", dtype=torch.float32),
        )
        y.fill_(float("nan"))
        f.fill_(float("nan"))

        def call():
            kwargs = dict(
                data,
                num_householder=3,
                scale=128**-0.5,
                output_final_state=True,
                output=y,
                output_state=f,
                use_qk_l2norm_in_kernel=(mode == "raw"),
            )
            if impl == "cudnn":
                del kwargs["cu_seqlens_cpu"]
            return b.chunk_gated_delta_product(
                **kwargs, backend="cudnn" if impl == "cudnn" else "cake"
            )

        before = scan.plan.cache_info()
        with patch.object(cake, "_PACKED_SCAN", impl == "pr"):
            if impl == "cudnn":
                call()
                continue
            graph = b.capture(call, args)
        after = scan.plan.cache_info()
        if (before != after) != (impl == "pr" and expected is not None):
            raise RuntimeError(f"unexpected schedule for {impl}, expected {expected}")
        old = y.clone(), f.clone()
        y.fill_(float("nan"))
        f.fill_(float("nan"))
        graph.replay()
        if any(
            not torch.equal(x, z) or not torch.isfinite(x).all()
            for x, z in zip((y, f), old, strict=True)
        ):
            raise RuntimeError("non-idempotent or nonfinite replay")
        graphs.append(graph)
    if args.check:
        against = {key: errors(value, ref) for key, value in outputs.items()}
        direct = {k: errors(outputs[k], outputs["cudnn"]) for k in ("base", "pr")}
        yield dict(
            fp32=against, cudnn=direct, passed=passes(against["base"], against["pr"])
        )
        return
    if args.profile:
        from flashinfer.testing import bench_gpu_time

        for name, graph in zip(("base", "pr"), graphs, strict=True):
            x = bench_gpu_time(
                graph.replay,
                enable_cupti=True,
                cold_l2_cache=False,
                dry_run_iters=5,
                repeat_iters=40,
            )
            yield dict(impl=name, median_ms=float(statistics.median(x)))
        return
    for cache in ("warm", "cold"):
        samples, blocks, mhz = [[], []], [[], []], [[], []]
        for r in range(args.pairs):
            for i in (0, 1) if (r // 2) % 2 == 0 else (1, 0):
                times, hz = b.time_block(
                    graphs[i], args.block, flush if cache == "cold" else None, clocks
                )
                if min(times) <= 0:
                    raise RuntimeError("invalid sample")
                samples[i].extend(times)
                blocks[i].append(statistics.median(times))
                mhz[i].append(hz)
        stats = b.ratio_stats([a / c for a, c in zip(*blocks, strict=True)])
        yield dict(
            cache=cache,
            base_us=statistics.median(samples[0]),
            pr_us=statistics.median(samples[1]),
            speedup=stats["p50"],
            ci95=stats["ci95"],
            blocks_us=blocks,
            clock_MHz=mhz,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pairs", type=int, default=28)
    p.add_argument("--block", type=int, default=3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--shapes", nargs="+")
    p.add_argument("--gates", nargs="+", default=["gfi", "gsat", "gmid", "gslow"])
    p.add_argument("--modes", nargs="+", default=["pre", "raw"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and (
        props.major,
        props.minor,
        props.multi_processor_count,
    ) == (10, 0, 152)
    print(props.name, torch.__version__, torch.version.cuda, flush=True)
    assert Path(cake.__file__).resolve().is_relative_to(root.resolve())
    work = list(
        b.workloads(
            "ABC", (10, 20, 40, 80), (8192, 16384, 32768, 65536), (0, 1, 4, 8, 15)
        )
    )
    assert len(work) == 88
    if args.extended:
        seen = {w["name"] for w in work}
        work = [w for w in b.set_cells("union+extras") if w["name"] not in seen]
        assert len(work) == 99
    if args.shapes:
        work = [w for w in work if w["name"] in args.shapes]
        assert len(work) == len(args.shapes)
    cases = [(w, g, m) for w in work for g in args.gates for m in args.modes]
    if args.check and not (args.shapes or args.extended):
        cases.append(
            (
                dict(name="long_H10_L1048576", H=10, lengths=[1048576], state=[1]),
                "gslow",
                "pre",
            )
        )
    flush = torch.empty(384 * 1024**2, device="cuda", dtype=torch.uint8)
    bad = 0
    with args.out.open("w") as log:
        for w, g, mode in cases:
            data = prepare(w, g, mode, args.seed)
            cu = tuple(data["cu_seqlens_cpu"].tolist())
            kind = scan.schedule(cu, w["H"], cu[-1])
            for row in measure(data, mode, args, kind, flush):
                row.update(
                    name=w["name"],
                    heads=w["H"],
                    gate=g,
                    mode=mode,
                    seed=args.seed,
                    route=kind or "stock",
                )
                bad += int(not row.get("passed", True))
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
            del data
    print(len(cases), "input cases,", bad, "failures")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
