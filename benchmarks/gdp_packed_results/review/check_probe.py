"""Device-only smoke check for the specializations of the packed probe."""

from array import array
import torch
from flashinfer.cake_gdp_backend import _packed_scan as scan

probe = scan.module().probe
for h, t, d in (
    (10, 8192, 0),
    (10, 16384, 15),
    (10, 32768, 0),
    (10, 32768, 15),
    (10, 65521, 15),
    (10, 65536, 0),
    (40, 8192, 0),
    (40, 10241, 1),
    (40, 16384, 4),
    (40, 32768, 15),
    (40, 65521, 15),
    (40, 65536, 0),
):
    cu = (*range(d + 1), t + d)
    kind = scan.schedule(cu, h, t + d)
    y, _, finer = scan.plan(cu, h, kind, scan.j._ZX_ROUTE_WORDS.get("sm_100a"))
    z = y.zx
    safe = torch.tensor(array("i", y.words), dtype=torch.int32, device="cuda")
    fine = (
        safe
        if finer is None or finer is y.words
        else torch.tensor(array("i", finer), dtype=torch.int32, device="cuda")
    )
    out = torch.empty_like(safe)
    mode = out.new_empty(1)
    flags = out.new_empty(z.flag_bytes // 4)
    g = torch.empty((t + d, h), device="cuda")
    b = torch.ones((3 * (t + d), h), device="cuda")
    cases = [(t, 1), (0, 0), (t, 1)]
    if h == 40 and t >= 65521:
        cases += [(t * 30 // 100, 0), (-1, 0), (t * 40 // 100, 1), (0, 0)]
    for length, expect in cases:
        g.fill_(0.75)
        if length == -1:
            g[d:, -1] = 0.9999
            for k in range(8):
                start = d + (t - 64) * k // 7
                g[start : start + 64, -1] = 0.75
        else:
            g[d : d + length, -1] = 0.9999
        flags.fill_(-1)
        mode.fill_(-7)
        probe(
            g[d:].data_ptr(),
            b[3 * d :].data_ptr(),
            t,
            h,
            z.bound,
            safe.data_ptr(),
            fine.data_ptr(),
            out.data_ptr(),
            out.numel(),
            4 * y.num_items,
            y.grid + 1,
            mode.data_ptr(),
            flags.data_ptr(),
            flags.numel(),
            0,
            torch.cuda.current_stream().cuda_stream,
        )
        assert mode.item() == expect
        if expect:
            assert (
                not flags.any()
                and not out[4 * y.num_items : 4 * y.num_items + y.grid + 1].any()
            )
        elif length == -1:
            expected = fine.clone()
            rows = expected[: 4 * 120].view(3, 40, 4)
            rows[:, :, 3] = 1098
            for i in range(3):
                rows[i, :, 2] = 1098 * i
            assert torch.equal(out, expected)
        elif length:
            assert torch.equal(out, fine) and not torch.equal(out, safe)
        else:
            assert torch.equal(out, fine) or torch.equal(out, safe)
    print(h, t, d, "ok")
