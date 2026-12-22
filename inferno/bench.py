import argparse
import json
from statistics import mean
from time import perf_counter

import torch

from .engine import Engine
from .model import DEFAULT, Model

def metrics(engine, prompt, requests, concurrency, tokens):
    gpu = engine.model.device.type == "cuda"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    jobs = []
    running = []
    start = perf_counter()
    while running or len(jobs) < requests:
        while len(running) < concurrency and len(jobs) < requests:
            job = engine.submit(prompt, tokens)
            running.append(job)
            jobs.append(job)
        engine.step()
        running = [r for r in running if not r.done]
    elapsed = perf_counter() - start
    ttft = [1000 * (r.times[0] - r.created) for r in jobs]
    gaps = [1000 * (b - a) for r in jobs for a, b in zip(r.times, r.times[1:])]
    total = sum(len(r.output) for r in jobs)
    return {
        "tokens": total,
        "seconds": elapsed,
        "tokens_per_second": total / elapsed,
        "requests_per_second": requests / elapsed,
        "mean_ttft_ms": mean(ttft),
        "mean_inter_token_ms": mean(gaps) if gaps else None,
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
        "kv_mib": engine.cache.data.nbytes / 2**20,
        "prefix_tokens": engine.cache.hits,
        "proposed": engine.proposed,
        "accepted": engine.accepted,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default = DEFAULT)
    parser.add_argument("--prompt", default = "The capital of France is")
    parser.add_argument("--device", choices = ["cpu", "cuda"], default = "cpu")
    parser.add_argument("--backend", choices = ["torch", "eager", "triton", "opencl"], default = "torch")
    parser.add_argument("--policy", choices = ["fifo", "sjf"], default = "fifo")
    parser.add_argument("--bits", type = int, choices = [0, 4, 8], default = 0)
    for name, value in {
        "requests": 8,
        "concurrency": 4,
        "tokens": 16,
        "batch": 8,
        "draft": 0,
        "threads": 4,
        "pages": 128,
    }.items():
        parser.add_argument("--" + name, type = int, default = value)
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.threads) < 1:
        parser.error("requests, concurrency and threads must be positive")
    torch.set_num_threads(args.threads)
    model = Model(args.model, args.bits, args.device, args.backend)
    engine = Engine(model, pages = args.pages, batch = args.batch, policy = args.policy, draft = args.draft)
    engine.submit("Warm up", 2)
    while engine.pending or engine.active:
        engine.step()
    print(
        json.dumps(
            vars(args) | metrics(engine, args.prompt, args.requests, args.concurrency, args.tokens),
            indent=2,
        )
    )

if __name__ == "__main__":
    main()
