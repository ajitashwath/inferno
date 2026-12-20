# inferno

Inferno is a small inference runtime for [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M). It implements the transformer and greedy generation loop directly with PyTorch tensor operations. Hugging Face Transformers is used only for reference tests.

## Run locally

Use Python 3.11 or later. In PowerShell, run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m inferno.bench
python -m uvicorn inferno.api:app --host 127.0.0.1 --port 8000
```

The first run downloads the model. For an offline run, point `--model` at a folder containing `config.json`, `tokenizer.json` and `model.safetensors`. Set `$env:INFERNO_MODEL = ".cache/smol"` before starting the API to use that local checkpoint.

From a second terminal, stream tokens with

```powershell
curl.exe -N http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d '{"prompt":"Once upon a time","max_tokens":32}'
```

Each server-sent event contains a token ID and its decoded text fragment. A fragment can be empty while the tokenizer waits for a complete character. The stream ends with `[DONE]`. Use one server worker so requests share a model, scheduler and cache.

## Runtime

| Module | Responsibility |
| --- | --- |
| [Model](inferno/model.py) | Embeddings, RMSNorm, RoPE, causal grouped-query attention, SwiGLU and output projection |
| [Pages](inferno/cache.py) | Fixed KV pool, reference counts, shared prompt pages and LRU eviction of idle prefixes |
| [Engine](inferno/engine.py) | Chunked prefill, continuous batching, scheduling and speculative verification |
| [Quantization](inferno/quant.py) | Per-row symmetric INT8 and packed signed INT4 projection weights |
| [GPU](inferno/gpu.py) | Optional Triton attention that reads KV pages directly and computes online softmax |
| [API](inferno/api.py) | FastAPI streaming, request admission and disconnect cleanup |

The scheduler admits requests between steps and reserves space for each request's prompt and generation limit. This simplifies capacity checks but can leave pages unused. The default pool holds 128 pages of 16 tokens each across all requests. Complete prompt pages can be shared. At least one prompt token is replayed to recover logits.

FIFO preserves arrival order. Shortest job first (`sjf`) uses prompt length plus the requested output limit. A request that cannot fit waits at the front of the queue. The Torch backend gathers pages into padded batches, so mixed prompt lengths can add work.

With `--draft 4`, the engine looks for a repeated suffix in the token history and proposes up to four following tokens. One target-model pass checks them. The first mismatch emits the target prediction and subsequent writes overwrite the rejected cache entries. No second checkpoint is required.

The API reads `INFERNO_DEVICE`, `INFERNO_BACKEND`, `INFERNO_BITS`, `INFERNO_THREADS`, `INFERNO_BATCH`, `INFERNO_PAGES`, `INFERNO_POLICY` and `INFERNO_DRAFT`. Defaults match the benchmark CLI.

## CPU benchmark

Single runs on an Intel Core i7-1355U with Windows, PyTorch 2.13.0 and four CPU threads. Each run generated 128 tokens across eight requests with four in flight. The prompt was “The capital of France is”. The KV pool occupied 90 MiB. Quantized runs used the optional C++ unpacker.

| Projection weights | Tokens/s | Requests/s | Mean first token (ms) | Mean inter-token gap (ms) |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 57.67 | 3.60 | 116.87 | 66.18 |
| INT8 | 41.70 | 2.61 | 109.88 | 94.96 |
| INT4 | 10.27 | 0.64 | 385.82 | 389.52 |

Quantization reduces stored projection weight size. Each linear operation expands weights before multiplication, which slowed both quantized runs. Embeddings, the vocabulary projection and KV cache remain floating point. Use `--bits 0` for FP32 on CPU or FP16 on CUDA.

To reproduce the comparison with MinGW on Windows, run

```powershell
New-Item -ItemType Directory -Force .cache
g++ -O3 -shared -std=c++17 native/unpack.cpp -o .cache/unpack.dll
$env:INFERNO_KERNELS = (Resolve-Path .cache/unpack.dll).Path
foreach ($bits in 0,8,4) {
    python -m inferno.bench --bits $bits --requests 8 --concurrency 4 --tokens 16
}
```

Leave `INFERNO_KERNELS` unset for pure PyTorch. The benchmark warms up before timing and excludes model loading and HTTP. First-token latency starts after tokenization and includes queueing. Inter-token latency averages gaps within each request. Speculative bursts can produce near-zero gaps. CUDA runs report peak PyTorch tensor allocation in MiB, including weights and KV storage. CPU runs report `null` for that field.

## Optional GPU paths

These paths require validation on NVIDIA hardware. With CUDA-enabled PyTorch on Linux, run

```bash
python -m pip install -e ".[gpu,test]"
python -m inferno.bench --device cuda --backend torch
python -m inferno.bench --device cuda --backend triton
nvcc -O3 -shared -Xcompiler -fPIC native/unpack.cpp native/unpack.cu -o libinferno.so
INFERNO_KERNELS="$PWD/libinferno.so" python -m inferno.bench --device cuda --backend triton --bits 4
```

## Tests

```powershell
python -m pytest -q
$env:INFERNO_MODEL = ".cache/smol"
python -m pytest -q tests/test_reference.py
```

The offline suite builds a tiny deterministic checkpoint. The reference test requires a local SmolLM2 checkpoint and compares logits with the Hugging Face implementation for mixed lengths, shared prefixes and cached multi-token decoding. The GPU test runs only when CUDA and Triton are available.

## Official references

[Llama architecture](https://huggingface.co/docs/transformers/model_doc/llama) · [PyTorch peak GPU memory](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.max_memory_allocated.html) · [Triton fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) · [CUDA programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [FastAPI streaming responses](https://fastapi.tiangolo.com/advanced/custom-response/)
