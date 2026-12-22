"""Trusted, fixed examples. No user or model source is executed here."""
import torch
import triton
import triton.language as tl


def fused(x, y):
    return torch.mul(x + y, x - y)


@triton.jit
def fused_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    a = tl.load(X + i, mask=mask, other=0)
    b = tl.load(Y + i, mask=mask, other=0)
    tl.store(Out + i, a * a - b * b, mask=mask)


def row_sum(x):
    return torch.sum(x, dim=-1)


@triton.jit
def row_sum_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, mask=col < N, other=0)
    total = tl.sum(x, axis=0)
    tl.store(Out + row, total)


def row_mean(x):
    return x.mean(dim=1)


@triton.jit
def row_mean_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, mask=col < N, other=0)
    total = tl.sum(x, axis=0)
    tl.store(Out + row, total / N)


def squares(x):
    return torch.sum(x * x, dim=1)


@triton.jit
def squares_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, mask=col < N, other=0)
    total = tl.sum(x * x, axis=0)
    tl.store(Out + row, total)


def rms(x, w):
    ms = torch.mean(x * x, dim=-1, keepdim=True)
    return x / torch.sqrt(ms + 1e-5) * w


@triton.jit
def rms_kernel(X, W, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * N + col
    mask = col < N
    x = tl.load(X + offset, mask=mask, other=0)
    w = tl.load(W + col, mask=mask, other=0)
    ms = tl.sum(x * x, axis=0) / N
    inv = tl.rsqrt(ms + 1e-5)
    tl.store(Out + offset, x * inv * w, mask=mask)


@triton.jit
def full_kernel(X, W, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * N + col
    x = tl.load(X + offset)
    w = tl.load(W + col)
    ms = tl.sum(x * x, axis=0) / BLOCK
    inv = tl.rsqrt(ms + 1e-5)
    tl.store(Out + offset, x * inv * w)


def main():
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    torch.manual_seed(8)
    for n in (1, 37, 128):
        x = torch.randn(5, n, device='cuda', dtype=torch.float32)
        x[0].zero_()
        x[1].fill_(1e-5)
        w = torch.randn(n, device='cuda', dtype=torch.float32)
        y = torch.randn_like(x)
        pairs = [(row_sum, row_sum_kernel, (x,)), (row_mean, row_mean_kernel, (x,)),
                 (squares, squares_kernel, (x,)), (rms, rms_kernel, (x, w)),
                 (fused, fused_kernel, (x.flatten(), y.flatten()))]
        if n == 128:
            pairs.append((rms, full_kernel, (x, w)))
        for ref, kernel, args in pairs:
            expected = ref(*args)
            out = torch.full_like(expected, float('nan'))
            size = x.numel() if ref is fused else n
            grid = (triton.cdiv(size, 128),) if ref is fused else (5,)
            kernel[grid](*args, out, size, BLOCK=128)
            torch.testing.assert_close(out, expected, rtol=2e-5, atol=2e-5)
            print(kernel.fn.__name__, tuple(args[0].shape), 'pass, max_abs_error=', (out-expected).abs().max().item())


if __name__ == '__main__':
    main()
