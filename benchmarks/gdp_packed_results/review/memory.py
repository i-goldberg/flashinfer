"""Measure active and allocator-reserved bytes before and after eager packed calls."""

import argparse
import json
import statistics
import time
import weakref

import torch
from compare import b, cake

parser = argparse.ArgumentParser()
parser.add_argument("--retain", action="store_true")
args = parser.parse_args()
assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_properties(0).multi_processor_count == 152
assert cake._PACKED_SCAN
allocate = cake._zx_buffers
refs = []


def observe(*a, **kw):
    buf = allocate(*a, **kw)
    refs.append(
        (weakref.ref(buf.tws), weakref.ref(buf.cws), buf.tws.numel() + buf.cws.numel())
    )
    return buf


cake._zx_buffers = observe


def snap():
    torch.cuda.synchronize()
    return dict(
        active=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        peak=torch.cuda.max_memory_allocated(),
        cache=sum(r.tws.numel() + r.cws.numel() for r in cake._ZX_BUFS_EAGER.values()),
    )


def case(stream, h, t, slow):
    with torch.cuda.stream(stream):
        d = b.make_inputs([t], [0], h, 65, "gfi")
        if slow:
            d["g"].fill_(0.9999)
        o = d["q"].new_empty((t, h, 64))
        state = torch.empty_like(d["initial_state"])

        def call():
            b.chunk_gated_delta_product(
                **d,
                num_householder=3,
                scale=128**-0.5,
                output_final_state=True,
                output=o,
                output_state=state,
                use_qk_l2norm_in_kernel=False,
                backend="cake",
            )

        torch.cuda.reset_peak_memory_stats()
        before = snap()
        mark = len(refs)
        call()
        first = snap()
        assert len(refs) == mark + 1
        assert all((x() is not None) == args.retain for x in refs[-1][:2])
        assert o.isfinite().all() and state.isfinite().all()
        samples = []
        for _j in range(7):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            for _i in range(4):
                call()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - tick) * 1e6 / 4)
        assert all((x() is not None) == args.retain for x in refs[-1][:2])
        after = snap()
        if not args.retain:
            assert (
                after["cache"] == 0 and after["active"] - before["active"] < 16 * 2**20
            )
        return dict(
            h=h,
            t=t,
            slow=slow,
            active_before=before["active"],
            active_first=first["active"],
            active_after=after["active"],
            reserved_after=after["reserved"],
            peak=after["peak"],
            cache=after["cache"],
            request=refs[-1][2],
            completed_us=statistics.median(samples),
        )


streams = [torch.cuda.Stream(), torch.cuda.Stream()]
for i, h, t, slow in [
    (0, 40, 8192, False),
    (0, 40, 65536, False),
    (0, 10, 8192, True),
    (1, 40, 65536, True),
    (1, 40, 8192, False),
]:
    v = case(streams[i], h, t, slow)
    print(json.dumps(dict(stream=i, **v, after_drop=snap())), flush=True)
if not args.retain:
    # Fail after allocation. The ordinary cache must remain empty.
    with torch.cuda.stream(streams[0]):
        d = b.make_inputs([8192], [0], 40, 65, "gfi")

        def fail(*a, **kw):
            observe(*a, **kw)
            raise RuntimeError("injected failure")

        cake._zx_buffers = fail
        try:
            b.chunk_gated_delta_product(
                **d,
                num_householder=3,
                scale=128**-0.5,
                output_final_state=True,
                use_qk_l2norm_in_kernel=False,
                backend="cake",
            )
        except RuntimeError as error:
            assert str(error) == "injected failure", error
        else:
            raise RuntimeError("expected allocation failure")
        assert all(x() is None for x in refs[-1][:2]) and not cake._ZX_BUFS_EAGER
        print("failure cleanup passed", flush=True)
