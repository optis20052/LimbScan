"""CUDA C kernels compiled when first needed (NVRTC, the compiler PyTorch's CUDA packages bring) and run on PyTorch's tensors, in its
own context and stream. The compiled code is kept in ~/.cache/limbscan (the image's cache folder), so a scan only loads it."""
import ctypes as C
import glob
import hashlib
import os

import torch

_LIB = {}


def _lib(name):
    if name not in _LIB:
        if name == 'cuda':
            _LIB[name] = C.CDLL('libcuda.so.1')
        else:
            base = os.path.dirname(os.path.dirname(torch.__file__))
            for f in [*glob.glob(base + '/nvidia/cuda_nvrtc/lib/libnvrtc.so*'), *glob.glob(os.path.join(os.path.dirname(torch.__file__), 'lib/libnvrtc*.so*')),
                      '/usr/local/cuda/lib64/libnvrtc.so.12', 'libnvrtc.so.12']:
                try:
                    _LIB[name] = C.CDLL(f)
                    break
                except OSError:
                    continue
            else:
                raise RuntimeError('no NVRTC')
    return _LIB[name]


def _ok(rc, what):
    if rc:
        raise RuntimeError(f'{what}: CUDA error {rc}')


def _compile(src, opts):
    rt = _lib('nvrtc')
    p = C.c_void_p()
    _ok(rt.nvrtcCreateProgram(C.byref(p), src.encode(), b'limb.cu', 0, None, None), 'nvrtcCreateProgram')
    o = (C.c_char_p * len(opts))(*[x.encode() for x in opts])
    rc = rt.nvrtcCompileProgram(p, len(opts), o)
    n = C.c_size_t()
    if rc:
        rt.nvrtcGetProgramLogSize(p, C.byref(n))
        b = C.create_string_buffer(n.value)
        rt.nvrtcGetProgramLog(p, b)
        raise RuntimeError(b.value.decode()[:3000])
    _ok(rt.nvrtcGetCUBINSize(p, C.byref(n)), 'nvrtcGetCUBINSize')
    b = C.create_string_buffer(n.value)
    _ok(rt.nvrtcGetCUBIN(p, b), 'nvrtcGetCUBIN')
    rt.nvrtcDestroyProgram(C.byref(p))
    return b.raw


class Kernels:
    """The kernels of one source: k = Kernels(src); k('name', (threads x, y), *arguments): tensors, ints and floats."""

    def __init__(self, src, **defines):
        torch.zeros(1, device='cuda')  # (PyTorch's context current)
        cc = torch.cuda.get_device_capability()
        opts = [f'--gpu-architecture=sm_{cc[0]}{cc[1]}', '--use_fast_math', '-std=c++14', *[f'-D{k}={v}' for k, v in defines.items()]]
        key = hashlib.sha1((src + ' '.join(opts) + str(torch.version.cuda)).encode()).hexdigest()[:16]
        d = os.path.join(os.path.expanduser('~'), '.cache', 'limbscan')
        f = os.path.join(d, key + '.cubin')
        try:
            code = open(f, 'rb').read()
        except OSError:
            code = _compile(src, opts)
            try:
                os.makedirs(d, exist_ok=True)
                open(f'{f}.{os.getpid()}', 'wb').write(code)
                os.replace(f'{f}.{os.getpid()}', f)
            except OSError:
                pass
        self.m = C.c_void_p()
        _ok(_lib('cuda').cuModuleLoadData(C.byref(self.m), code), 'cuModuleLoadData')
        self.f = {}

    def __call__(self, name, size, *args, block=None):
        cu = _lib('cuda')
        if name not in self.f:
            h = C.c_void_p()
            _ok(cu.cuModuleGetFunction(C.byref(h), self.m, name.encode()), name)
            self.f[name] = h
        v = []
        for a in args:
            if torch.is_tensor(a):
                assert a.is_cuda and a.is_contiguous()
                v.append(C.c_void_p(a.data_ptr()))
            elif isinstance(a, float):
                v.append(C.c_float(a))
            else:
                v.append(C.c_int(int(a)))
        ptr = (C.c_void_p * len(v))(*[C.cast(C.pointer(x), C.c_void_p) for x in v])
        size = (size,) if isinstance(size, int) else tuple(size)
        block = block or ((256,) if len(size) == 1 else (16, 16))
        g = [-(-s // b) for s, b in zip(size, block)] + [1] * (3 - len(size))
        b = list(block) + [1] * (3 - len(size))
        st = torch.cuda.current_stream().cuda_stream
        _ok(cu.cuLaunchKernel(self.f[name], *g, *b, 0, C.c_void_p(st), ptr, None), name)
