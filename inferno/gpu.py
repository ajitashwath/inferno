import torch
import triton
import triton.language as tl


@triton.jit
def attend(
    Q,
    K,
    V,
    Table,
    Pos,
    Out,
    length,
    stride,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    head = row % H
    token = row // H
    batch = token // W
    stop = tl.load(Pos + token)
    dims = tl.arange(0, D)
    query = tl.load(Q + row * D + dims).to(tl.float32)
    acc = tl.zeros([D], tl.float32)
    total = 0.0
    peak = -float("inf")
    for start in range(0, length, BLOCK):
        indices = start + tl.arange(0, BLOCK)
        valid = indices <= stop
        page = tl.load(Table + batch * stride + indices // PAGE, mask=valid, other=0)
        slot = page * PAGE + indices % PAGE
        offset = (slot * KV + head // (H // KV))[:, None] * D + dims[None, :]
        keys = tl.load(K + offset, mask=valid[:, None], other=0.0)
        values = tl.load(V + offset, mask=valid[:, None], other=0.0)
        scores = tl.sum(keys * query[None, :], 1) * SCALE
        scores = tl.where(valid, scores, -float("inf"))
        updated = tl.maximum(peak, tl.max(scores, 0))
        factor = tl.exp(peak - updated)
        prob = tl.exp(scores - updated)
        acc = acc * factor + tl.sum(values * prob[:, None], 0)
        total = total * factor + tl.sum(prob, 0)
        peak = updated
    tl.store(Out + row * D + dims, acc / total)


def paged(q, keys, values, table, pos, size, length):
    batch, width, heads, dim = q.shape
    if dim & (dim - 1):
        raise ValueError("Triton requires a power-of-two head dimension")
    output = torch.empty_like(q)
    attend[(batch * width * heads,)](
        q,
        keys,
        values,
        table,
        pos,
        output,
        length,
        table.size(1),
        heads,
        keys.size(1),
        dim,
        width,
        size,
        32,
        dim**-0.5,
    )
    return output.flatten(2)
