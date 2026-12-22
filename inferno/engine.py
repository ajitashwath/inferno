from dataclasses import dataclass, field
from time import perf_counter

from .cache import Pages

@dataclass(eq = False)
class Request:
    prompt: list[int]
    limit: int
    created: float = field(default_factory = perf_counter)
    output: list[int] = field(default_factory = list)
    times: list[float] = field(default_factory = list)
    table: list[int] = field(default_factory = list)
    cursor: int = 0
    done: bool = False


def propose(tokens, count):
    if count <= 0:
        return []
    for size in range(min(4, len(tokens) - 1), 0, -1):
        suffix = tokens[-size:]
        for end in range(len(tokens) - 1, size - 1, -1):
            if tokens[end - size : end] == suffix:
                return tokens[end : end + count]
    return []


class Engine:
    def __init__(self, model, pages = 128, page_size = 16, batch = 8, policy = "fifo", draft = 0, chunk = 128):
        if min(pages, page_size, batch, chunk) < 1 or draft < 0 or policy not in ("fifo", "sjf"):
            raise ValueError("Invalid scheduler configuration")
        self.model = model
        self.cache = Pages(model, pages, page_size)
        self.batch = batch
        self.policy = policy
        self.draft = draft
        self.chunk = chunk
        self.pending = []
        self.active = []
        self.proposed = self.accepted = 0

    def submit(self, text, limit):
        prompt = self.model.tokenizer.encode(text, add_special_tokens = False).ids
        capacity = len(prompt) + limit
        if not prompt or limit < 1:
            raise ValueError("A prompt and positive generation limit are required")
        if capacity > min(self.model.limit, self.cache.size * self.cache.count):
            raise ValueError("Request exceeds context or KV pool capacity")
        req = Request(prompt, limit)
        self.pending.append(req)
        return req

    def admit(self):
        if self.policy == "sjf":
            self.pending.sort(key=lambda r: len(r.prompt) + r.limit)
        while self.pending and len(self.active) < self.batch:
            req = self.pending[0]
            allocation = self.cache.acquire(req.prompt, len(req.prompt) + req.limit)
            if allocation is None:
                break
            req.table, req.cursor = allocation
            self.active.append(self.pending.pop(0))

    def cancel(self, req):
        if req in self.pending:
            self.pending.remove(req)
        if req in self.active:
            self.cache.release(req.table)
            self.active.remove(req)
        req.done = True

    def inputs(self, req):
        if not req.output:
            return req.prompt[req.cursor : req.cursor + self.chunk], []
        remaining = req.limit - len(req.output) - 1
        draft = []
        if self.draft:
            draft = propose(req.prompt + req.output, min(remaining, self.draft))
        return [req.output[-1]] + draft, draft

    def step(self):
        self.admit()
        if not self.active:
            return []
        group = list(self.active)
        batches, drafts = zip(*(self.inputs(r) for r in group))
        width = 1 + max(map(len, drafts))
        scores = self.model.forward(
            self.cache, batches, [r.cursor for r in group], [r.table for r in group], width
        )
        predictions = scores.argmax(-1).tolist()
        events = []
        for req, tokens, draft, row in zip(group, batches, drafts, predictions):
            if not req.output:
                req.cursor += len(tokens)
                if req.cursor < len(req.prompt):
                    continue
                self.cache.publish(req.prompt, req.table)
            else:
                req.cursor += 1
            self.proposed += len(draft)
            for i, token in enumerate(row[-len(draft) - 1 :]):
                req.output.append(token)
                req.times.append(perf_counter())
                events.append((req, token))
                if token in self.model.stop_tokens or len(req.output) == req.limit:
                    self.cancel(req)
                    break
                if i == len(draft) or draft[i] != token:
                    break
                self.accepted += 1
                req.cursor += 1
        return events
