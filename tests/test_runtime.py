import json
import os

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from inferno.api import create_app
from inferno.cache import Pages
from inferno.engine import Engine
from inferno.model import Model
from inferno.quant import Linear
from tests.mixed import check_mixed_pages


@pytest.fixture
def model(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(7)
    config = {
        "model_type": "llama",
        "hidden_act": "silu",
        "eos_token_id": 15,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "hidden_size": 16,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
        "tie_word_embeddings": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(16)}, unk_token="0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    weights = {
        "model.embed_tokens.weight": torch.randn(16, 16),
        "model.norm.weight": torch.ones(16),
    }
    for i in range(2):
        base = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[base + norm + ".weight"] = torch.ones(16)
        for name in ("q", "k", "v", "o", "gate", "up", "down"):
            group = "self_attn" if len(name) == 1 else "mlp"
            rows = 8 if name in ("k", "v") else 16
            weights[base + group + "." + name + "_proj.weight"] = torch.randn(rows, 16) * 0.05
    save_file(weights, tmp_path / "model.safetensors")
    return Model(tmp_path)


@pytest.mark.parametrize("bits", [4, 8])
def test_quant(bits):
    weights = torch.randn(32, 64)
    weights[0] = 0
    layer = Linear(weights, bits)
    assert layer.weight.nbytes == weights.numel() * bits // 8
    expected = (weights / layer.scale).round() * layer.scale
    torch.testing.assert_close(layer.expand(torch.ones(1, 64)), expected)
    for batch in range(1, 6):
        x = torch.randn(64, batch).T
        torch.testing.assert_close(layer.apply(x), x @ expected.T, atol=2e-5, rtol=1e-5)


def test_shards(model, tmp_path):
    weights = load_file(tmp_path / "model.safetensors")
    mapping = {}
    for i in range(2):
        filename = f"model-{i + 1:05}-of-00002.safetensors"
        part = {k: weights[k] for k in list(weights)[i::2]}
        save_file(part, tmp_path / filename)
        mapping.update(dict.fromkeys(part, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    eager = Model(tmp_path, backend="eager")
    args = ([[1, 2, 3], [2]], [0, 0], [[2, 0], [1]])
    torch.testing.assert_close(
        model.forward(Pages(model, 3, 2), *args), eager.forward(Pages(eager, 3, 2), *args)
    )


@pytest.mark.skipif(not os.getenv("INFERNO_OPENCL"), reason="requires OpenCL GPU")
@pytest.mark.parametrize("bits", [4, 8])
def test_opencl(model, tmp_path, bits):
    host = Model(tmp_path, bits)
    gpu = Model(tmp_path, bits, backend="opencl")
    args = ([[1, 2, 3], [2]], [0, 0], [[2, 0], [1]])
    torch.testing.assert_close(
        host.forward(Pages(host, 3, 2), *args),
        gpu.forward(Pages(gpu, 3, 2), *args),
        atol=1e-4,
        rtol=1e-4,
    )


def test_sharing_and_eviction(model):
    cache = Pages(model, 3, 2)
    prompt = [1, 2, 3]
    table, _ = cache.acquire(prompt, 4)
    cache.publish(prompt, table)
    shared, start = cache.acquire(prompt, 4)
    assert start == 2 and table[0] == shared[0] and table[1] != shared[1]
    assert cache.acquire(prompt, 4) is None
    cache.release(table)
    cache.release(shared)
    assert not any(cache.refs)
    cache.acquire([9], 6)
    assert not cache.index


def test_scheduler(model):
    engine = Engine(model, pages=5, page_size=2, policy="sjf", batch=2)
    long = engine.submit("1 2", 4)
    short = engine.submit("1", 1)
    mid = engine.submit("1", 2)
    engine.step()
    assert short.done and not long.output and mid.output
    engine.step()
    assert mid.done and long.output
    engine.cancel(long)
    assert not any(engine.cache.refs)
    with pytest.raises(ValueError):
        engine.submit("1", 10)


def test_capacity_backpressure(model):
    engine = Engine(model, pages=4, page_size=2)
    first = engine.submit("1", 2)
    waiting = engine.submit("1 2", 4)
    engine.step()
    assert waiting in engine.pending and not first.done
    engine.step()
    assert first.done and not waiting.output
    engine.step()
    assert waiting.output


def test_speculation(model):
    def run(draft):
        engine = Engine(model, page_size=2, draft=draft, chunk=2)
        jobs = [engine.submit(p, 9) for p in ("1 1 2 1", "3 3 3")]
        while engine.pending or engine.active:
            engine.step()
        assert not any(engine.cache.refs)
        return [j.output for j in jobs], engine

    expected, _ = run(0)
    actual, engine = run(3)
    assert expected == actual
    assert 0 < engine.accepted < engine.proposed


def test_low_memory(model, tmp_path):
    path = tmp_path / "model.safetensors"
    weights = {key: value.bfloat16() for key, value in load_file(path).items()}
    save_file(weights, tmp_path / "compact.safetensors")
    index = {"weight_map": dict.fromkeys(weights, "compact.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    regular = Model(tmp_path)
    compact = Model(tmp_path, low_memory=True)
    assert compact.embedding.dtype == torch.bfloat16
    assert compact.blocks[0]["q"].weight.dtype == torch.bfloat16
    args = ([[1, 2, 3], [2]], [0, 0], [[2, 0], [1]])
    torch.testing.assert_close(
        regular.forward(Pages(regular, 3, 2), *args),
        compact.forward(Pages(compact, 3, 2), *args),
    )


def test_mixed_batch(model):
    prefix = "1 2 " * 9
    prompts = ["1", "2 3 4 5 6", prefix + "3", prefix + "4 " * 35]
    check_mixed_pages(model, prefix, prompts)


def test_single_line(model, monkeypatch):
    pieces = iter(["\n", "\n", " New", " Delhi.", "\nWhat"])
    monkeypatch.setattr("inferno.api.DecodeStream.step", lambda *args: next(pieces))
    engine = Engine(model)
    with TestClient(create_app(lambda: engine)) as client:
        response = client.post("/generate", json={"prompt": "1", "single_line": True})
        lines = [s for s in response.text.splitlines() if s]
        assert lines[-1] == "data: [DONE]"
        assert "".join(json.loads(s[6:])["text"] for s in lines[:-1]) == "New Delhi."
        assert not engine.active and not any(engine.cache.refs)


def test_api(model):
    engine = Engine(model)
    with TestClient(create_app(lambda: engine)) as client:
        response = client.post("/generate", json={"prompt": "1 2", "max_tokens": 3})
        lines = [s for s in response.text.splitlines() if s]
        assert len(lines) == 4 and lines[-1] == "data: [DONE]"
        assert json.loads(lines[0][6:])["token"] == 2
        assert client.post("/generate", json={"prompt": "1", "max_tokens": 80}).status_code == 422
    assert not any(engine.cache.refs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu(model, tmp_path):
    pytest.importorskip("triton")
    for bits in (0, 4, 8):
        gpu = Model(tmp_path, bits, "cuda", "triton")
        cache = Pages(gpu, 12, 8)
        args = (cache, [[1] * 34, [2, 3]], [0, 0], [[4, 3, 1, 7, 9], [5]])
        actual = gpu.forward(*args)
        reference = Model(tmp_path, bits, "cuda", "torch")
        torch.testing.assert_close(actual, reference.forward(*args), rtol=0.02, atol=0.02)
