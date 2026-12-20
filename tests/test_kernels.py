import os

import pytest
import torch

from inferno.quant import Linear

interpret = os.getenv("TRITON_INTERPRET") == "1"
device = "cpu" if interpret else "cuda"
pytestmark = pytest.mark.skipif(
    not interpret and not torch.cuda.is_available(), reason="requires CUDA or TRITON_INTERPRET=1"
)


@pytest.mark.parametrize("bits", [4, 8])
def test_projection(bits):
    torch.manual_seed(19)
    x = torch.randn(2, 272, device=device, dtype=torch.float16)
    layer = Linear(torch.randn(16, 272, device=device, dtype=torch.float16), bits, "triton")
    expected = x.float() @ layer.expand(x).float().T
    torch.testing.assert_close(layer.apply(x).float(), expected, atol=0.04, rtol=0.005)


def test_paged_attention():
    from inferno.gpu import paged

    torch.manual_seed(42)
    keys, values = torch.randn(2, 64, 2, 64, device=device, dtype=torch.float16)
    q = torch.randn(2, 2, 4, 64, device=device, dtype=torch.float16)
    table = torch.tensor([[2, 0, 3], [1, 0, 0]], device=device)
    pos = torch.tensor([[32, 33], [3, 4]], device=device)
    actual = paged(q, keys, values, table, pos, 16, 34)
    for b in range(2):
        for i in range(2):
            idx = torch.arange(int(pos[b, i]) + 1, device=device)
            slots = table[b, idx // 16] * 16 + idx % 16
            k = keys[slots].repeat_interleave(2, dim=1).float()
            v = values[slots].repeat_interleave(2, dim=1).float()
            probs = ((q[b, i].float() * k).sum(-1) / 8).softmax(0)
            expected = (probs[..., None] * v).sum(0).flatten()
            torch.testing.assert_close(actual[b, i].float(), expected, atol=0.002, rtol=0.002)
