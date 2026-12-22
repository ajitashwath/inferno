from collections import OrderedDict
from math import ceil

import torch

class Pages:
    def __init__(self, model, count, size):
        self.size = size
        self.count = count
        shape = (model.layers, 2, count * size, model.kv_heads, model.dim)
        self.data = torch.empty(shape, device = model.device, dtype = model.dtype)
        self.idle = OrderedDict.fromkeys(range(count))
        self.refs = [0] * count
        self.keys = {}
        self.index = {}
        self.hits = 0

    def acquire(self, prompt, capacity):
        needed = ceil(capacity / self.size)
        table = []
        # Replay at least one token to recover the next-token logits.
        for end in range(self.size, len(prompt), self.size):
            page = self.index.get(tuple(prompt[:end]))
            if page is None:
                break
            self.idle.pop(page, None)
            self.refs[page] += 1
            table.append(page)

        start = len(table) * self.size
        if needed - len(table) > len(self.idle):
            self.release(table)
            return None

        self.hits += start
        while len(table) < needed:
            page, _ = self.idle.popitem(last = False)
            if page in self.keys:
                del self.index[self.keys.pop(page)]
            self.refs[page] = 1
            table.append(page)
        return table, start

    def publish(self, prompt, table):
        for end in range(self.size, len(prompt), self.size):
            key = tuple(prompt[:end])
            page = table[end // self.size - 1]
            if key not in self.index:
                self.keys[page] = key
                self.index[key] = page

    def release(self, table):
        for page in table:
            self.refs[page] -= 1
            if not self.refs[page]:
                self.idle[page] = None
                if page not in self.keys:
                    self.idle.move_to_end(page, last = False)
