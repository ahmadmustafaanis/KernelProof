"""Deliberate one-character FlashAttention error. Run: python examples/flash_tail_bug.py

Only the score mask is wrong. All memory accesses retain their original bounds.
The regression test checks that the kernel differs from the good one by one '='.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def flash_kernel(Q, K, V, Out, Max, Sum, M, N, D: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, PARTIAL: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    offset = r[:, None]*D + d[None, :]
    q = tl.load(Q + offset, r[:, None] < M, 0.)
    m = tl.full((BM,), float("-inf"), tl.float32)
    z = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    for start in range(0, N, BN):
        j = start + tl.arange(0, BN)
        kv = j[:, None]*D + d[None, :]
        k = tl.load(K + kv, j[:, None] < N, 0.)
        v = tl.load(V + kv, j[:, None] < N, 0.)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * (D ** -0.5)
        scores = tl.where(j[None, :] <= N, scores, float("-inf"))
        new_m = tl.maximum(m, tl.max(scores, 1))
        scale = tl.exp(m - new_m)
        p = tl.exp(scores - new_m[:, None])
        acc = acc * scale[:, None] + tl.dot(p, v, input_precision="ieee")
        z = z * scale + tl.sum(p, 1)
        m = new_m
    if PARTIAL:
        tl.store(Max + r, m, r < M)
        tl.store(Sum + r, z, r < M)
        tl.store(Out + offset, acc, r[:, None] < M)
    else:
        tl.store(Out + offset, acc / z[:, None], r[:, None] < M)


def main():
    from advanced_gpu import attention, flash_kernel as correct
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    q = torch.zeros((1, 32), device='cuda', dtype=torch.float32)
    for n in (32, 33):
        k = q.new_zeros((n, 32))
        v = torch.ones_like(k)
        expected = attention(q, k, v)
        good, bad = torch.empty_like(q), torch.empty_like(q)
        for kernel, out in ((correct, good), (flash_kernel, bad)):
            kernel[(1,)](q, k, v, out, None, None, 1, n, 32, 32, 32, False)
        torch.testing.assert_close(good, expected, rtol=2e-5, atol=2e-5)
        # With identical scores, one extra zero-valued lane changes only the denominator.
        torch.testing.assert_close(bad, torch.full_like(bad, 1. if n == 32 else 33/34))
        matches = torch.allclose(bad, expected, rtol=2e-5, atol=2e-5)
        print(f'N={n} PyTorch={expected[0,0].item():.8f} correct={good[0,0].item():.8f} '
              f'buggy={bad[0,0].item():.8f} max_abs_error={(bad-expected).abs().max().item():.8f} '
              f'buggy_matches={matches}')
        if matches != (n == 32):
            raise AssertionError('expected a mismatch only for the partial tile')


if __name__ == '__main__':
    main()
