from functools import lru_cache

import numpy as np
import pyopencl as cl
import torch

SOURCE = """
kernel void project(global const char* weights, global const float* scales,
                    global const float* x, global float* y, int cols, int bits) {
    int row = get_global_id(0);
    int batch = get_global_id(1);
    float sum = 0;
    for (int i = 0; i < cols; ++i) {
        int index = row * cols + i;
        int w = weights[bits == 8 ? index : index / 2];
        if (bits == 4) {
            int nibble = (w >> (4 * (i % 2))) & 15;
            w = (nibble ^ 8) - 8;
        }
        sum = fma(x[batch * cols + i], (float)w, sum);
    }
    y[batch * get_global_size(0) + row] = sum * scales[row];
}
"""

@lru_cache
def runtime():
    devices = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]
    if not devices:
        raise RuntimeError("No OpenCL GPU available")
    context = cl.Context([devices[0]])
    return cl.CommandQueue(context), cl.Program(context, SOURCE).build()

def upload(queue, tensor):
    flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
    return cl.Buffer(queue.context, flags, hostbuf = tensor.contiguous().numpy())


class Projection:
    def __init__(self, weights, scales, bits):
        self.queue, program = runtime()
        self.kernel = cl.Kernel(program, "project")
        self.weights = upload(self.queue, weights)
        self.scales = upload(self.queue, scales)
        self.rows = len(weights)
        self.bits = np.int32(bits)

    def apply(self, x):
        cols = x.size(-1)
        grid = (self.rows, x.numel() // cols)
        result = torch.empty((*x.shape[:-1], self.rows), dtype = torch.float32)
        out = cl.Buffer(self.queue.context, cl.mem_flags.WRITE_ONLY, result.nbytes)
        self.kernel(
            self.queue,
            grid,
            None,
            self.weights,
            self.scales,
            upload(self.queue, x.float()),
            out,
            np.int32(cols),
            self.bits,
        )
        cl.enqueue_copy(self.queue, result.numpy(), out, is_blocking = True)
        return result
