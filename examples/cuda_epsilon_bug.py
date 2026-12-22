"""Run with CUDA PyTorch + nvcc: python examples/cuda_epsilon_bug.py.

Compile only the pinned, reviewed fixture and one fixed one-digit mutation.
The first input replays KernelProof's exact witness; the second exposes why
an ordinary FP32 tolerance check can overlook the same mistake.
"""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

import torch


def run(source, directory, x, w):
    path = Path(directory) / 'rms.cu'
    path.write_bytes(source)
    major, minor = torch.cuda.get_device_capability()
    lib = path.with_suffix('.so')
    subprocess.run(['nvcc', '-O2', f'-arch=sm_{major}{minor}', '--shared',
                    '-Xcompiler', '-fPIC', path, '-o', lib], cwd=directory, check=True)
    launch = ct.CDLL(str(lib)).launch
    p, i = ct.c_void_p, ct.c_int
    launch.argtypes, launch.restype = [i, p, p, p, i, i, p], i
    out = torch.full_like(x, float('nan'))
    status = launch(4, x.data_ptr(), w.data_ptr(), out.data_ptr(), *x.shape,
                    torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f'CUDA launch error {status}')
    torch.cuda.synchronize()
    return out


def main():
    src = Path(__file__).with_name('cuda_fixed.cu').read_bytes()
    if sha256(src).hexdigest() != 'c9b6e059d2893f36714157909af8c73c653cb262c29b4bd40ae20920606740ef':
        raise RuntimeError('CUDA fixture changed: review before updating the pinned hash')
    bad = src.replace(b'1e-5f', b'1e-6f', 1)
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    print('N=3, w=3, FP32, rtol=atol=2e-5, reference eps=1e-5, mutated eps=1e-6')
    for val in (2., 0.001):
        x = torch.full((1, 3), val, device='cuda', dtype=torch.float32)
        w = x.new_full((3,), 3.)
        mean_sq = x.square().mean(-1, keepdim=True)
        ref = x / torch.sqrt(mean_sq + 1e-5) * w
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            good = run(src, a, x, w)
            wrong = run(bad, b, x, w)
        tol = dict(rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(good, ref, **tol)
        torch.testing.assert_close(wrong, x / torch.sqrt(mean_sq + 1e-6) * w, **tol)
        matches = torch.allclose(wrong, ref, **tol)
        print(f'x={val:g} PyTorch={ref[0,0].item():.9f} correct={good[0,0].item():.9f} '
              f'wrong={wrong[0,0].item():.9f} wrong_matches={matches}')
        if matches != (val == 2.):
            raise AssertionError('expected only the ordinary input to pass the tolerance check')


if __name__ == '__main__':
    main()
