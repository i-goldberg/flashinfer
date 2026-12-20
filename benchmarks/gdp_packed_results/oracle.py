"""Independent direct recurrence and precision checks. Uses the API's *linear* gates."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import math
import torch


@lru_cache(None)
def _load():
    f = ct.CDLL(str(Path(__file__).resolve().parent / "reference.so")).reference
    f.argtypes = [ct.c_void_p] * 9 + [
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_int,
        ct.c_void_p,
    ]
    f.restype = ct.c_int
    return f


def reference(d, norm=False):
    t, h, _ = d["q"].shape
    n = d["cu_seqlens_cpu"].numel() - 1
    o = torch.empty((t, h, 64), device=d["q"].device, dtype=torch.float32)
    s = o.new_empty(n, h, 64, 128)
    args = [d[k] for k in ("q", "k", "v", "g", "beta", "cu_seqlens")] + [
        d.get("initial_state"),
        o,
        s,
    ]
    dtypes = (
        [torch.bfloat16] * 3 + [torch.float32] * 2 + [torch.int32] + [torch.float32] * 3
    )
    shapes = [
        (t, h, 128),
        (3 * t, h, 128),
        (3 * t, h, 64),
        (t, h),
        (3 * t, h),
        (n + 1,),
        (n, h, 64, 128),
        o.shape,
        s.shape,
    ]
    for x, ty, shape in zip(args, dtypes, shapes, strict=True):
        if x is not None and (
            not x.is_cuda
            or x.device != o.device
            or x.shape != shape
            or x.dtype != ty
            or not x.is_contiguous()
        ):
            raise ValueError("oracle needs dense aligned API operands")
    with torch.cuda.device(o.device):
        rc = _load()(
            *(None if x is None else x.data_ptr() for x in args),
            h,
            n,
            128**-0.5,
            int(norm),
            torch.cuda.current_stream().cuda_stream,
        )
    if rc:
        raise RuntimeError(f"sequential CUDA launch failed ({rc})")
    return o, s


def error(x, y):
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
    # A million-token output should not need a second full FP32 scratch buffer.
    a, b, mx = 0.0, 0.0, 0.0
    for i, j in zip(
        x.reshape(-1).split(2**24), y.reshape(-1).split(2**24), strict=True
    ):
        if not i.numel():
            continue
        diff = i.float() - j.float()
        r, ref, peak = torch.stack(
            (diff.norm(), j.float().norm(), diff.abs().amax())
        ).tolist()
        if not all(map(math.isfinite, (r, ref, peak))):
            raise FloatingPointError("nonfinite output, state or reference")
        a += r * r
        b += ref * ref
        mx = max(mx, peak)
    return dict(rel=math.sqrt(a / b) if b else (0.0 if not a else math.inf), max_abs=mx)


def errors(pair, ref):
    return {key: error(x, y) for key, x, y in zip(("o", "S"), pair, ref, strict=True)}


def passes(base, test):
    # Do not pad a zero baseline error. Max absolute error is reported separately.
    return all(
        math.isfinite(test[k]["rel"]) and test[k]["rel"] <= 1.5 * base[k]["rel"]
        for k in ("o", "S")
    )
