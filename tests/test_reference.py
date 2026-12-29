import gc
import os

import pytest
import torch

from inferno.cache import Pages
from inferno.model import Model
from tests.mixed import check_mixed_pages


@pytest.mark.skipif("INFERNO_MODEL" not in os.environ, reason="needs checkpoint")
def test_mixed_pages():
    torch.set_num_threads(4)
    model = Model(
        os.environ["INFERNO_MODEL"], low_memory=os.getenv("INFERNO_LOW_MEMORY", "1") == "1"
    )
    prefix = "Answer the following geography question in one sentence. Give the city and country. Keep the answer brief. "
    prompts = [
        "Hello",
        "What is the capital of India?",
        prefix + "Where is Paris?",
        prefix
        + "Consider the history of the city and its location on the river. " * 3
        + "Where is London?",
    ]
    check_mixed_pages(model, prefix, prompts)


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
