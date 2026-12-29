import ctypes
import os

import torch
import torch.nn.functional as F


def load_library():
    path = os.getenv("INFERNO_KERNELS")
    if not path:
        return None
    lib = ctypes.CDLL(path)
    lib.unpack.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    lib.unpack.restype = None
    if hasattr(lib, "fused"):
        lib.fused.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
        lib.fused.restype = None
    if hasattr(lib, "unpackCuda"):
        lib.unpackCuda.argtypes = lib.unpack.argtypes + [ctypes.c_void_p]
    return lib


library = load_library()


class Linear:
    def __init__(self, weight, bits, backend="torch"):
        self.backend = backend
        self.bits = bits
        if bits == 0:
            self.weight = weight
            return
        if bits not in (4, 8):
            raise ValueError("Expected 0, 4 or 8 bits")
        limit = 2 ** (bits - 1) - 1
        self.scale = weight.float().abs().amax(1, keepdim=True).clamp_min(1e-8) / limit
        values = (weight / self.scale).round().clamp(-limit, limit).to(torch.int8)
        if bits == 4:
            if weight.size(1) % 2:
                raise ValueError("INT4 requires even input width")
            values = (values[:, ::2] & 15) | (values[:, 1::2] << 4)
        self.weight = values.contiguous()
        if backend == "opencl":
            from .opencl import Projection

            self.projection = Projection(self.weight, self.scale, bits)

    def expand(self, x):
        w = self.weight
        if self.bits == 0:
            return w
        if x.device != w.device or x.size(-1) != w.size(1) * (8 // self.bits):
            raise ValueError("Input device or width does not match weights")
        if library and x.is_cuda and x.dtype == torch.float16 and hasattr(library, "unpackCuda"):
            out = x.new_empty((len(w), x.size(-1)))
            with torch.cuda.device(x.device):
                status = library.unpackCuda(
                    w.data_ptr(),
                    self.scale.data_ptr(),
                    out.data_ptr(),
                    len(w),
                    x.size(-1),
                    self.bits,
                    torch.cuda.current_stream().cuda_stream,
                )
            if status:
                raise RuntimeError(f"CUDA unpack failed with status {status}")
            return out
        if library and not x.is_cuda:
            out = torch.empty((len(w), x.size(-1)), dtype=torch.float32)
            library.unpack(
                w.data_ptr(), self.scale.data_ptr(), out.data_ptr(), len(w), x.size(-1), self.bits
            )
            return out
        if self.bits == 4:
            w = torch.stack(((w << 4) >> 4, w >> 4), -1).flatten(1)
        return (w * self.scale).to(x.dtype)

    def apply(self, x):
        if not self.bits:
            return F.linear(x, self.weight.to(x.dtype))
        w = self.weight
        cols = x.size(-1)
        batch = x.numel() // cols
        if x.device != w.device or cols != w.size(1) * (8 // self.bits):
            raise ValueError("Input device or width does not match weights")
        if self.backend == "opencl":
            return self.projection.apply(x)
        if self.backend == "triton" and batch <= 8:
            from .gpu import quantized

            return quantized(x, w, self.scale, self.bits)
        if (
            hasattr(library, "fused")
            and x.device.type == "cpu"
            and x.dtype == torch.float32
            and 0 < batch <= 4
            and cols % 8 == 0
        ):
            x = x.contiguous()
            out = x.new_empty((*x.shape[:-1], len(w)))
            library.fused(
                w.data_ptr(),
                self.scale.data_ptr(),
                x.data_ptr(),
                out.data_ptr(),
                len(w),
                cols,
                batch,
                self.bits,
                torch.get_num_threads(),
            )
            return out
        return F.linear(x, self.expand(x))
