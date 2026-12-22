"""Run python examples/cuda_gpu.py on Linux with CUDA PyTorch and nvcc.

Only the adjacent trusted cuda_fixed.cu is compiled. No proposal inputs.
"""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA PyTorch and an NVIDIA GPU are required')
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    major, minor = torch.cuda.get_device_capability()
    source = Path(__file__).resolve().with_name('cuda_fixed.cu')
    with tempfile.TemporaryDirectory(prefix='cuda-fixed-') as tmp:
        lib = Path(tmp).resolve() / 'fixed.so'
        subprocess.run(['nvcc', '-O2', f'-arch=sm_{major}{minor}', '--shared',
                        '-Xcompiler', '-fPIC', source, '-o', lib],
                       cwd=tmp, env=dict(os.environ, TMPDIR=tmp), check=True)
        launch = ct.CDLL(str(lib)).launch
        ptr, integer = ct.c_void_p, ct.c_int
        launch.argtypes = [integer, ptr, ptr, ptr, integer, integer, ptr]
        launch.restype = integer
        stream = torch.cuda.current_stream()
        torch.manual_seed(8)
        rows = 5
        for n in (1, 37, 128):
            x = torch.randn(rows, n, device='cuda', dtype=torch.float32)
            x[0].zero_()
            x[1].fill_(1e-5)
            y = torch.randn_like(x)
            w = torch.randn_like(x[0])
            diff = ((x + y) * (x - y)).flatten()
            normalized = x / torch.sqrt(x.square().mean(1, keepdim=True) + 1e-5)
            # Order matches the fixed launch switch. Only rms uses w instead of y.
            cases = [('fused', y, diff), ('row_sum', None, x.sum(1)),
                     ('row_mean', None, x.mean(1)), ('row_squares', None, x.square().sum(1)),
                     ('rms', w, normalized * w), ('fused_wrong', y, diff)]
            for op, (name, other, expected) in enumerate(cases):
                # NaNs flag missing stores; a full extra block catches tail writes.
                storage = x.new_full((expected.numel() + 128,), float('nan'))
                out = storage[:expected.numel()].view_as(expected)
                tail = storage[expected.numel():]
                status = launch(op, x.data_ptr(), None if other is None else other.data_ptr(),
                                out.data_ptr(), rows, n, stream.cuda_stream)
                if status:
                    raise RuntimeError(f'{name} n={n}: CUDA launch error {status}')
                stream.synchronize()
                if not tail.isnan().all().item():
                    raise AssertionError(f'{name} n={n}: wrote beyond output')
                tolerance = dict(rtol=2e-5, atol=2e-5)
                error = (out - expected).abs().max().item()
                if name == 'fused_wrong':
                    # Verify the intended bug, not just an arbitrary failure.
                    torch.testing.assert_close(out, (x.square() + y.square()).flatten(), **tolerance)
                    if torch.allclose(out, expected, **tolerance):
                        raise AssertionError('negative control unexpectedly matched')
                    print(name, n, 'rejected as expected, max_abs_error=', error)
                else:
                    torch.testing.assert_close(out, expected, **tolerance)
                    print(name, n, 'pass, max_abs_error=', error)


if __name__ == '__main__':
    main()
