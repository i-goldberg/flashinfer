"""Device-only smoke check for the two specializations of the packed probe."""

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
        if finer is y.words
        else torch.tensor(array("i", finer), dtype=torch.int32, device="cuda")
    )
    out = torch.empty_like(safe)
    mode = out.new_empty(1)
    flags = out.new_empty(z.flag_bytes // 4)
    g = torch.empty((t + d, h), device="cuda")
    b = torch.ones((3 * (t + d), h), device="cuda")
    for gate, expect in ((0.9999, 1), (0.75, 0), (0.9999, 1)):
        g.fill_(0.75)
        g[d:, -1] = gate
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
        else:
            assert torch.equal(out, fine) or torch.equal(out, safe)
    print(h, t, d, "ok")
