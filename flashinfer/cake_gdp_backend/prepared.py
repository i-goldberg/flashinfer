# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Experimental eager GDP launch plan for a single dense, contiguous sequence.

The caller owns a fixed [0,T] offsets pair and supplies distinct, non-overlapping
operands with identical layouts. Prepare once per stream and layout. No CUDA
graph or data-dependent probe result is cached.
"""

from contextvars import ContextVar
import torch

_record = ContextVar("cake_record", default=None)


def _submit(fn, args, probe=False):
    sink = _record.get()
    if sink is not None:
        sink.append((fn, args, probe))
    fn(*args)


def _layout(t):
    return t.shape, t.dtype, t.device, t.stride()


def prepare(call, *operands):
    """Run a fixed dense CAKE call once and bind its native TVM entry.

    Operands in order: Q, K, V, gate, beta, initial, output, final, [checkpoint].
    Only for RN without normalization, transforms, indexing or hybrid dispatch.
    """
    from . import cake_jit as jit

    stream = torch.cuda.current_stream()
    layout = tuple(map(_layout, operands))
    ptrs = {t.data_ptr(): i for i, t in enumerate(operands)}
    if len(ptrs) != len(operands) or not all(t.is_contiguous() for t in operands):
        raise ValueError("expected distinct contiguous operands")
    launches = []
    token = _record.set(launches)
    try:
        call(*operands)
    finally:
        _record.reset(token)
    if len(launches) != 1:
        raise NotImplementedError("expected one native call")
    fn, args, probe = launches[0]
    template = list(args)
    slots = []
    for pos, value in enumerate(template):
        if isinstance(value, torch.Tensor) and value.data_ptr() in ptrs:
            i = ptrs[value.data_ptr()]
            # RN uses an unread int64 placeholder aliasing the FP16 pool.
            # Retain neither its storage nor a reference to the first batch.
            if value.dtype == torch.int64 and i == 5:
                template[pos] = torch.empty_like(value)
                continue
            if _layout(value) != layout[i]:
                raise NotImplementedError("unexpected operand view")
            slots.append((pos, i))
            template[pos] = None
    if set(i for _, i in slots) != set(range(len(operands))):
        raise NotImplementedError("unmapped input or output")
    if probe and args[0] != operands[3].data_ptr():
        raise NotImplementedError("unexpected probe ABI")
    dev = jit.ffi_cuda_device(stream.device.index)

    def run(*live):
        if torch.cuda.current_stream() != stream or tuple(map(_layout, live)) != layout:
            raise ValueError("rebuild plan for new stream or layout")
        params = template.copy()
        for pos, i in slots:
            params[pos] = live[i]
        if probe:
            params[0] = live[3].data_ptr()
        with jit.tvm_ffi.use_raw_stream(dev, stream.cuda_stream):
            fn(*params)

    return run
