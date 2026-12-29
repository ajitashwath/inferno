# LLM Inference Engine from Scratch

Inferno (our LLM Inference Engine) runs [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) and compatible Llama checkpoints. It implements the transformer and greedy generation loop with PyTorch tensors. Hugging Face Transformers is used only for reference tests.

```mermaid
flowchart LR
    A[FastAPI streams] --> B[Pending requests]
    B --> C[FIFO or shortest job first]
    C --> D[Active batch]
    D --> E[Prefill or speculative decode]
    E --> F[Transformer]
    F <--> G[KV pages and prefix index]
    F --> H[Verify and emit tokens]
    H -->|Continue| D
    H -->|Finish or cancel| I[Release pages]
    H --> A
```

## Run locally
Use Python 3.11 or later. In PowerShell, run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m inferno.bench
python -m uvicorn inferno.api:app --host 127.0.0.1 --port 8000
```

The first run downloads the model. For an offline run, point `--model` at a folder containing `config.json`, `tokenizer.json` and either `model.safetensors` or a `model.safetensors.index.json` file with its shards. Set `$env:INFERNO_MODEL = ".cache/smol"` before starting the API to use that local checkpoint.

To try a larger model, run

```powershell
python -m inferno.bench --model HuggingFaceTB/SmolLM2-360M --requests 4 --tokens 8
```

Both sizes passed logit checks against Transformers. The 360M model produced 29.92 tokens/s in one four-request CPU run with 32 generated tokens and a 160 MiB KV pool. Other Llama checkpoints need bias-free projections, SiLU, standard non-interleaved RoPE without scaling and a tokenizer JSON. Chat templates are outside the runtime.

For short answers, add `"single_line": true` to the request. The stream skips leading whitespace and ends after the first nonempty line. The token budget includes skipped tokens. Multiline output remains the default.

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
| [OpenCL](inferno/opencl.py) | Optional packed projection kernels for a GPU with an OpenCL driver |
| [API](inferno/api.py) | FastAPI streaming, request admission and disconnect cleanup |

The scheduler admits requests between steps and reserves space for each request's prompt and generation limit. This simplifies capacity checks but can leave pages unused. The default pool holds 128 pages of 16 tokens each across all requests. Complete prompt pages can be shared. At least one prompt token is replayed to recover logits.

```mermaid
flowchart LR
    A[Request A] --> A0[Logical page 0]
    B[Request B] --> B0[Logical page 0]
    A0 --> P7[Physical page 7 · shared prefix]
    B0 --> P7
    A --> A1[Logical page 1] --> P2[Physical page 2 · A]
    B --> B1[Logical page 1] --> P5[Physical page 5 · B]
```

Use `--backend eager` to inspect the handwritten attention calculation. The default `torch` backend uses [scaled dot product attention](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html) with the same causal mask. Both paths gather KV pages. The Triton path reads the page table inside the kernel.

FIFO preserves arrival order. Shortest job first (`sjf`) uses prompt length plus the requested output limit. A request that cannot fit waits at the front of the queue. The Torch backend gathers pages into padded batches, so mixed prompt lengths can add work.

With `--draft 4`, the engine looks for a repeated suffix in the token history and proposes up to four following tokens. One target-model pass checks them. The first mismatch emits the target prediction and subsequent writes overwrite the rejected cache entries. No second checkpoint is required.

The API reads `INFERNO_DEVICE`, `INFERNO_BACKEND`, `INFERNO_BITS`, `INFERNO_THREADS`, `INFERNO_BATCH`, `INFERNO_PAGES`, `INFERNO_POLICY` and `INFERNO_DRAFT`. Defaults match the benchmark CLI.

## CPU benchmark

Baseline runs from commit `ee26457` used SmolLM2-135M on an Intel Core i7-1355U with Windows, PyTorch 2.13.0 and four CPU threads. Each run generated 128 tokens across eight requests with four in flight. The prompt was “The capital of France is”. The KV pool occupied 90 MiB. Quantized runs used the optional C++ unpacker.

| Projection weights | Tokens/s | Requests/s | Mean first token (ms) | Mean inter-token gap (ms) |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 57.67 | 3.60 | 116.87 | 66.18 |
| INT8 | 41.70 | 2.61 | 109.88 | 94.96 |
| INT4 | 10.27 | 0.64 | 385.82 | 389.52 |

Quantization reduces stored projection weight size. In the baseline, each linear operation expanded weights before multiplication, which slowed both quantized runs. Embeddings, the vocabulary projection and KV cache remain floating point. Use `--bits 0` for FP32 on CPU or FP16 on CUDA.

To reproduce the comparison with MinGW on Windows, run

```powershell
New-Item -ItemType Directory -Force .cache
g++ -O3 -shared -std=c++17 native/unpack.cpp -o .cache/unpack.dll
$env:INFERNO_KERNELS = (Resolve-Path .cache/unpack.dll).Path
foreach ($bits in 0,8,4) {
    python -m inferno.bench --backend eager --bits $bits --requests 8 --concurrency 4 --tokens 16
}
```

Leave `INFERNO_KERNELS` unset for pure PyTorch. The benchmark warms up before timing and excludes model loading and HTTP. First-token latency starts after tokenization and includes queueing. Inter-token latency averages gaps within each request. Speculative bursts can produce near-zero gaps. CUDA runs report peak PyTorch tensor allocation in MiB, including weights and KV storage. CPU runs report `null` for that field.

### Fused CPU projections

With AVX2 and FMA, the native library can unpack signed weights in registers and accumulate a dot product directly. This path handles one to four input rows with widths divisible by eight. Larger prefills use the regular unpacker.

```powershell
g++ -O3 -std=c++17 -mavx2 -mfma -fopenmp -shared -static native/unpack.cpp -o .cache/fused.dll
$env:INFERNO_KERNELS = (Resolve-Path .cache/fused.dll).Path
python -m inferno.bench --bits 4
```

In a separate paired comparison with the default Torch attention backend, each mode generated 128 tokens using the workload above. These are individual measurements on a laptop. Compare the columns within each row.

| Format | Unpack then multiply (tokens/s) | Fused projection (tokens/s) |
| --- | ---: | ---: |
| INT4 | 7.25 | 19.00 |
| INT8 | 31.95 | 20.14 |

For this workload, use `fused.dll` for INT4 and `unpack.dll` for INT8. Both libraries are optional.

## Optional GPU paths

The Intel Iris Xe path runs quantized projections on the GPU and attention on the CPU. It copies activations between them and keeps host and device copies of the packed weights. A three-token INT4 smoke test on SmolLM2-135M completed at 4.02 tokens/s. GPU memory counters cover CUDA only.

```powershell
python -m pip install -e ".[opencl,test]"
$env:INFERNO_OPENCL = "1"
python -m pytest -q tests/test_runtime.py -k opencl
python -m inferno.bench --backend opencl --bits 4 --requests 1 --tokens 3
```

The Triton kernels passed interpreter tests and compiled offline for SM80. Execution on NVIDIA hardware is still pending. Triton fuses unpacking and projection for up to eight input rows. Larger batches use the optional CUDA unpacker or PyTorch followed by a floating-point matrix multiply. With CUDA-enabled PyTorch on Linux, run

```bash
python -m pip install -e ".[gpu,test]"
python -m inferno.bench --device cuda --backend torch
python -m inferno.bench --device cuda --backend triton
nvcc -O3 -shared -Xcompiler -fPIC native/unpack.cpp native/unpack.cu -o libinferno.so
INFERNO_KERNELS="$PWD/libinferno.so" python -m inferno.bench --device cuda --backend triton --bits 4
```

## Tests

For unquantized CPU inference, set `$env:INFERNO_LOW_MEMORY = "1"` before starting the API or use `Model(source, low_memory=True)`. This keeps BF16 matrices in checkpoint storage and converts each projection to FP32 as needed. The vocabulary projection runs in blocks of 2,048 rows. This saves memory at the cost of repeated conversions. The pretrained mixed-batch test defaults to this mode. Set the variable to `"0"` to test the regular loader.

Run `python -m pytest -qs tests/test_runtime.py::test_mixed_batch` to compare a four-request batch with independent runs. The test warms a shared page, checks its reference count and verifies that every page is released. Set `INFERNO_MODEL` and run `python -m pytest -qs tests/test_reference.py::test_mixed_pages` for the pretrained version.
```powershell
python -m pytest -q
$env:INFERNO_MODEL = ".cache/smol"
python -m pytest -q tests/test_reference.py
```

The offline suite builds a tiny deterministic checkpoint. The reference test accepts a local directory or a Hugging Face model ID and compares logits for mixed lengths, shared prefixes and cached multi-token decoding. With Triton installed, run `TRITON_INTERPRET=1 python -m pytest -q tests/test_kernels.py` on Linux for CPU emulation.

## GitHub workflows
[Test and package](.github/workflows/ci.yml) checks formatting, runs CPU and interpreter tests, then uploads a wheel and source archive. Manual runs also compare both pretrained checkpoints. Pushing a version tag matching `v*` creates a draft GitHub release after the tests pass.

[CUDA validation](.github/workflows/gpu.yml) runs only on manual dispatch. Use a trusted [self-hosted Linux x64 runner](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/use-in-a-workflow) labeled `gpu` with NVIDIA drivers, CUDA-enabled PyTorch, Python 3.11+ and nvcc. The job checks device availability, builds the native library, compares kernels and saves six benchmark JSON files.

## Official references
[Llama architecture](https://huggingface.co/docs/transformers/model_doc/llama) · [PyTorch peak GPU memory](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.max_memory_allocated.html) · [Triton fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) · [CUDA programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [FastAPI streaming responses](https://fastapi.tiangolo.com/advanced/custom-response/)
