import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer

from .quant import Linear

DEFAULT = "HuggingFaceTB/SmolLM2-135M"


class Model:
    def __init__(self, source=DEFAULT, bits=0, device="cpu", backend="torch"):
        root = Path(source)
        if not root.is_dir():
            root = Path(
                snapshot_download(
                    source, allow_patterns=["config.json", "tokenizer.json", "model.safetensors"]
                )
            )
        cfg = json.loads((root / "config.json").read_text())
        if (
            cfg["model_type"] != "llama"
            or cfg.get("rope_scaling")
            or cfg.get("attention_bias")
            or cfg.get("mlp_bias")
            or cfg["hidden_act"] != "silu"
        ):
            raise ValueError("Expected a bias-free Llama checkpoint with standard RoPE")
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.eos = cfg["eos_token_id"]
        self.layers = cfg["num_hidden_layers"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.dim = cfg["hidden_size"] // self.heads
        self.limit = cfg["max_position_embeddings"]
        self.eps = cfg["rms_norm_eps"]
        self.backend = backend
        if backend == "triton" and self.device.type != "cuda":
            raise ValueError("Triton requires CUDA")
        freq = torch.arange(0, self.dim, 2, device=device).float() / self.dim
        angles = torch.outer(torch.arange(self.limit, device=device), cfg["rope_theta"] ** -freq)
        self.cos = angles.cos().to(self.dtype)
        self.sin = angles.sin().to(self.dtype)
        self.blocks = []
        with safe_open(root / "model.safetensors", framework="pt") as file:

            def read(name):
                return file.get_tensor(name + ".weight").to(device=device, dtype=self.dtype)

            self.embedding = read("model.embed_tokens")
            self.output = self.embedding if cfg["tie_word_embeddings"] else read("lm_head")
            self.norm = read("model.norm")
            for i in range(self.layers):
                base = f"model.layers.{i}."
                block = {
                    "pre": read(base + "input_layernorm"),
                    "post": read(base + "post_attention_layernorm"),
                }
                for name in ("q", "k", "v", "o", "gate", "up", "down"):
                    group = "self_attn" if len(name) == 1 else "mlp"
                    block[name] = Linear(read(base + group + "." + name + "_proj"), bits)
                self.blocks.append(block)

    def normalize(self, x, weight):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * weight

    def attention(self, q, keys, values, slots, mask):
        k = keys[slots].repeat_interleave(self.heads // self.kv_heads, dim=2)
        v = values[slots].repeat_interleave(self.heads // self.kv_heads, dim=2)
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)
        scores = scores.float().mul(self.dim**-0.5).masked_fill(mask, -torch.inf)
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
        if self.backend == "torch":
            idx = torch.arange(length, device=device).expand(len(batches), -1)
            ends = pos.max(1).values
            slots = physical(idx.minimum(ends[:, None]))
            mask = idx[:, None, None, :] > pos[:, None, :, None]
        else:
            from .gpu import paged

        def rotate(y):
            a, b = y.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

        x = self.embedding[tokens]
        for layer, block in enumerate(self.blocks):
            y = self.normalize(x, block["pre"])
            q = rotate(block["q"].apply(y).unflatten(-1, (self.heads, self.dim)))
            k = rotate(block["k"].apply(y).unflatten(-1, (self.kv_heads, self.dim)))
            v = block["v"].apply(y).unflatten(-1, (self.kv_heads, self.dim))
            keys, values = cache.data[layer]
            keys[writes], values[writes] = k[valid], v[valid]
            if self.backend == "torch":
                context = self.attention(q, keys, values, slots, mask)
            else:
                context = paged(q, keys, values, table, pos, cache.size, length)
            x = x + block["o"].apply(context)
            y = self.normalize(x, block["post"])
            hidden = F.silu(block["gate"].apply(y)) * block["up"].apply(y)
            x = x + block["down"].apply(hidden)

        rows = torch.arange(len(batches), device=device)[:, None]
        columns = (lengths[:, None] - verify + torch.arange(verify, device=device)).clamp_min(0)
        return F.linear(self.normalize(x[rows, columns], self.norm), self.output).float()
