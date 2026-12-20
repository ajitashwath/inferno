import gc
import os

import pytest
import torch

from inferno.cache import Pages
from inferno.model import Model


@pytest.mark.skipif("INFERNO_MODEL" not in os.environ, reason="needs checkpoint")
def test_reference():
    from transformers import LlamaForCausalLM

    torch.set_num_threads(4)
    source = os.environ["INFERNO_MODEL"]
    prompts = [[25, 72, 501, 300, 41], [33, 811]]
    reference = LlamaForCausalLM.from_pretrained(source, attn_implementation="eager").eval()
    with torch.no_grad():
        expected = [reference(torch.tensor([p + [77, 45]])).logits[0, -3:].clone() for p in prompts]
    del reference
    gc.collect()
    model = Model(source)
    cache = Pages(model, 12, 2)
    tables = [cache.acquire(p, 8)[0] for p in prompts]
    logits = model.forward(cache, prompts, [0, 0], tables)
    cache.publish(prompts[0], tables[0])
    shared, start = cache.acquire(prompts[0], 8)
    assert start == 4
    hit = model.forward(cache, [[41]], [start], [shared])
    torch.testing.assert_close(hit[0], logits[0], atol=0.001, rtol=0.001)
    with torch.no_grad():
        for i, p in enumerate(prompts):
            actual = model.forward(cache, [[77, 45]], [len(p)], [tables[i]], 2)
            torch.testing.assert_close(
                torch.cat((logits[i], actual[0])), expected[i], atol=0.001, rtol=0.001
            )
