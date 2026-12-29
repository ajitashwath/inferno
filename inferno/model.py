import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer

from .quant import Linear

DEFAULT = "HuggingFaceTB/SmolLM2-135M"


def checkpoint(source):
    root = Path(source)
    if root.is_dir():
        return root
    return Path(
        snapshot_download(
            source,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "model.safetensors",
                "model.safetensors.index.json",
                "model-*-of-*.safetensors",
            ],
        )
    )


class Model:
    def __init__(self, source=DEFAULT, bits=0, device="cpu", backend="torch", low_memory=False):
        root = checkpoint(source)
        cfg = json.loads((root / "config.json").read_text())
        if (
            cfg["model_type"] != "llama"
            or cfg.get("rope_scaling")
            or cfg.get("attention_bias")
            or cfg.get("mlp_bias")
            or cfg.get("rope_interleaved")
            or cfg["hidden_act"] != "silu"
        ):
            raise ValueError("Expected a bias-free Llama checkpoint with standard RoPE")
        self.device = torch.device(device)
        if low_memory and (self.device.type != "cpu" or bits):
            raise ValueError("Low-memory mode requires unquantized CPU inference")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.eos = cfg["eos_token_id"]
        self.stop_tokens = set(self.eos if isinstance(self.eos, list) else [self.eos])
        self.layers = cfg["num_hidden_layers"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg.get("num_key_value_heads", self.heads)
        self.dim = cfg.get("head_dim") or cfg["hidden_size"] // self.heads
        if self.heads % self.kv_heads or self.dim % 2:
            raise ValueError("Invalid grouped-query or rotary dimensions")
        self.limit = cfg["max_position_embeddings"]
        self.eps = cfg["rms_norm_eps"]
        self.backend = backend
        if backend not in ("torch", "eager", "triton", "opencl"):
            raise ValueError("Unknown attention backend")
        if backend == "opencl" and (not bits or self.device.type != "cpu"):
            raise ValueError("OpenCL requires a CPU host and 4 or 8 bit weights")
        if backend == "triton" and self.device.type != "cuda":
            raise ValueError("Triton requires CUDA")
        freq = torch.arange(0, self.dim, 2, device=device).float() / self.dim
        angles = torch.outer(
            torch.arange(self.limit, device=device), cfg.get("rope_theta", 10000) ** -freq
        )
        self.cos = angles.cos().to(self.dtype)
        self.sin = angles.sin().to(self.dtype)
        self.blocks = []
        index = root / "model.safetensors.index.json"
        shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}
        with ExitStack() as stack:
            files = {}

            def read(name):
                key = name + ".weight"
                shard = shards[key] if shards else "model.safetensors"
                if Path(shard).name != shard or not shard.endswith(".safetensors"):
                    raise ValueError("Invalid checkpoint shard name")
                if shard not in files:
                    files[shard] = stack.enter_context(safe_open(root / shard, framework="pt"))
                tensor = files[shard].get_tensor(key)
                if low_memory and tensor.ndim == 2:
                    return tensor
                return tensor.to(device=device, dtype=self.dtype)

            self.embedding = read("model.embed_tokens")
            self.output = self.embedding if cfg.get("tie_word_embeddings") else read("lm_head")
            self.norm = read("model.norm")
            for i in range(self.layers):
                base = f"model.layers.{i}."
                block = {
                    "pre": read(base + "input_layernorm"),
                    "post": read(base + "post_attention_layernorm"),
                }
                for name in ("q", "k", "v", "o", "gate", "up", "down"):
                    group = "self_attn" if len(name) == 1 else "mlp"
                    block[name] = Linear(read(base + group + "." + name + "_proj"), bits, backend)
                self.blocks.append(block)

    def normalize(self, x, weight):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * weight

    def attention(self, q, keys, values, slots, mask):
        k = keys[slots].repeat_interleave(self.heads // self.kv_heads, dim=2)
        v = values[slots].repeat_interleave(self.heads // self.kv_heads, dim=2)
        if self.backend != "eager":
            result = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
            )
            return result.transpose(1, 2).flatten(2)
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)
        scores = scores.float().mul(self.dim**-0.5).masked_fill(~mask, -torch.inf)
        result = scores.softmax(-1).to(v.dtype) @ v.transpose(1, 2)
        return result.transpose(1, 2).flatten(2)

    @torch.inference_mode()
    def forward(self, cache, batches, starts, tables, verify=1):
        device = self.device
        width = max(map(len, batches))
        length = max(s + len(b) for s, b in zip(starts, batches))
        tokens = torch.tensor([b + [0] * (width - len(b)) for b in batches], device=device)
        lengths = torch.tensor(list(map(len, batches)), device=device)
        offsets = torch.arange(width, device=device)
        valid = offsets < lengths[:, None]
        pos = torch.tensor(starts, device=device)[:, None] + offsets * valid
        cos, sin = self.cos[pos][:, :, None], self.sin[pos][:, :, None]
        pages = max(map(len, tables))
        table = torch.tensor([t + [0] * (pages - len(t)) for t in tables], device=device)

        def physical(indices):
            return table.gather(1, indices // cache.size) * cache.size + indices % cache.size

        writes = physical(pos)[valid]
        if self.backend != "triton":
            idx = torch.arange(length, device=device).expand(len(batches), -1)
            ends = pos.max(1).values
            slots = physical(idx.minimum(ends[:, None]))
            mask = idx[:, None, None, :] <= pos[:, None, :, None]
        else:
            from .gpu import paged

        def rotate(y):
            a, b = y.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

        x = self.embedding[tokens].to(self.dtype)
        for layer, block in enumerate(self.blocks):
            y = self.normalize(x, block["pre"])
            q = rotate(block["q"].apply(y).unflatten(-1, (self.heads, self.dim)))
            k = rotate(block["k"].apply(y).unflatten(-1, (self.kv_heads, self.dim)))
            v = block["v"].apply(y).unflatten(-1, (self.kv_heads, self.dim))
            keys, values = cache.data[layer]
            keys[writes], values[writes] = k[valid], v[valid]
            if self.backend != "triton":
                context = self.attention(q, keys, values, slots, mask)
            else:
                context = paged(q, keys, values, table, pos, cache.size, length)
            x = x + block["o"].apply(context)
            y = self.normalize(x, block["post"])
            hidden = F.silu(block["gate"].apply(y)) * block["up"].apply(y)
            x = x + block["down"].apply(hidden)

        rows = torch.arange(len(batches), device=device)[:, None]
        columns = (lengths[:, None] - verify + torch.arange(verify, device=device)).clamp_min(0)
        hidden = self.normalize(x[rows, columns], self.norm)
        if self.output.dtype != hidden.dtype:
            return torch.cat(
                [F.linear(hidden, part.float()) for part in self.output.split(2048)], -1
            )
        return F.linear(hidden, self.output).float()
