"""Tiny optional CUDA comparisons: python examples/advanced_gpu.py.

Contiguous float32, positive extents, power-of-two tiles. Numerical checks
only, not proofs. The runner simulates two KV shards on one GPU; the real
collective functions require an initialized process group and are not run.
"""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


# Adjacent pairs; cos and sin have one entry per pair, already position-indexed.
def rope(x, cos, sin):
    a = x[..., 0::2]
    b = x[..., 1::2]
    return torch.stack((a*cos - b*sin, b*cos + a*sin), dim=-1).reshape_as(x)


@triton.jit
def rope_kernel(X, Cos, Sin, Out, Pairs, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < Pairs
    a = tl.load(X + 2*i, valid, 0.)
    b = tl.load(X + 2*i + 1, valid, 0.)
    c = tl.load(Cos + i, valid, 0.)
    s = tl.load(Sin + i, valid, 0.)
    tl.store(Out + 2*i, a*c - b*s, valid)
    tl.store(Out + 2*i + 1, b*c + a*s, valid)


def swiglu(gate, up):
    return torch.nn.functional.silu(gate) * up


@triton.jit
def swiglu_kernel(Gate, Up, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(Gate + i, i < N, 0.)
    u = tl.load(Up + i, i < N, 0.)
    tl.store(Out + i, g * tl.sigmoid(g) * u, i < N)


# One program per row, BLOCK >= D.
def layernorm(x, weight, bias):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps=1e-5)


@triton.jit
def layernorm_kernel(X, W, B, Out, D, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    i = tl.program_id(0) * D + col
    x = tl.load(X + i, col < D, 0.)
    mean = tl.sum(x, 0) / D
    centered = tl.where(col < D, x - mean, 0.)
    var = tl.sum(centered * centered, 0) / D
    w = tl.load(W + col, col < D, 0.)
    b = tl.load(B + col, col < D, 0.)
    tl.store(Out + i, centered * tl.rsqrt(var + 1.e-5) * w + b, col < D)


def mm(a, b):
    return torch.matmul(a, b)


@triton.jit
def mm_kernel(A, B, Out, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(A + r[:, None]*K + k[None, :], (r[:, None] < M) & (k[None, :] < K), 0.)
        b = tl.load(B + k[:, None]*N + c[None, :], (k[:, None] < K) & (c[None, :] < N), 0.)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(Out + r[:, None]*N + c[None, :], acc, (r[:, None] < M) & (c[None, :] < N))


# One program per row. First stream the statistics, then emit probabilities.
def softmax(x):
    return torch.softmax(x, dim=-1)


@triton.jit
def softmax_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0) * N
    m = tl.full((), float("-inf"), tl.float32)
    z = tl.full((), 0., tl.float32)
    for start in range(0, N, BLOCK):
        i = start + tl.arange(0, BLOCK)
        x = tl.load(X + row + i, i < N, float("-inf"))
        new_m = tl.maximum(m, tl.max(x, 0))
        z = z * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), 0)
        m = new_m
    for start in range(0, N, BLOCK):
        i = start + tl.arange(0, BLOCK)
        x = tl.load(X + row + i, i < N, float("-inf"))
        tl.store(Out + row + i, tl.exp(x - m) / z, i < N)


# Single noncausal head, Q[M,D], K,V[N,D], D a power of two >= 16.
# PARTIAL=False returns the normalized result. True exposes local statistics
# for a distributed merge, without materializing the M x N score matrix.
def attention(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])[0, 0]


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
        scores = tl.where(j[None, :] < N, scores, float("-inf"))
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


# Replicated queries, equal-sized nonempty KV shards, initialized process group.
def distributed_attention(q, k, v):
    keys = [torch.empty_like(k) for _ in range(dist.get_world_size())]
    values = [torch.empty_like(v) for _ in range(dist.get_world_size())]
    dist.all_gather(keys, k)
    dist.all_gather(values, v)
    return attention(q, torch.cat(keys), torch.cat(values))


def partial_flash(q, k, v):
    rows, d = q.shape
    acc = torch.empty_like(q)
    m = q.new_empty((rows,))
    z = torch.empty_like(m)
    flash_kernel[(triton.cdiv(rows, 32),)](q, k, v, acc, m, z, rows, k.shape[0], d, 32, 32, True)
    return acc, m, z


def distributed_flash(q, k, v):
    acc, m, z = partial_flash(q, k, v)
    global_m = m.clone()
    dist.all_reduce(global_m, op=dist.ReduceOp.MAX)
    scale = torch.exp(m - global_m)
    acc.mul_(scale[:, None])
    z.mul_(scale)
    dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    dist.all_reduce(z, op=dist.ReduceOp.SUM)
    return acc / z[:, None]


def compare(name, actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    error = (actual - expected).abs().max().item()
    print(f'{name}: pass, shape={tuple(actual.shape)}, max_abs_error={error:.3g}')


def main():
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False

    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.float32)

    x, theta = rand(7, 38), rand(7, 19)
    c, s = theta.cos(), theta.sin()
    out = torch.empty_like(x)
    rope_kernel[(triton.cdiv(c.numel(), 64),)](x, c, s, out, c.numel(), 64)
    compare('RoPE', out, rope(x, c, s))

    up = rand(*x.shape)
    swiglu_kernel[(triton.cdiv(x.numel(), 64),)](x, up, out, x.numel(), 64)
    compare('SwiGLU', out, swiglu(x, up))

    x[0].fill_(2.)  # zero variance row, plus padding in the reduction
    w, b = rand(38), rand(38)
    layernorm_kernel[(7,)](x, w, b, out, 38, 64)
    compare('LayerNorm', out, layernorm(x, w, b))

    a, b = rand(37, 45), rand(45, 51)
    out = a.new_empty((37, 51))
    mm_kernel[(2, 2)](a, b, out, 37, 51, 45, 32, 32, 32)
    compare('Tiled matmul', out, mm(a, b))

    x = rand(7, 83)
    x[0, -1] = 1000.  # late maximum would overflow an unstabilized exp
    out = torch.empty_like(x)
    softmax_kernel[(7,)](x, out, 83, 32)
    compare('Online softmax', out, softmax(x))

    q, k, v = rand(35, 32), rand(74, 32), rand(74, 32)
    expected = attention(q, k, v)
    out = torch.empty_like(q)
    flash_kernel[(2,)](q, k, v, out, None, None, 35, 74, 32, 32, 32, False)
    compare('FlashAttention', out, expected)

    # Simulate MAX and SUM all-reduces, not inter-device communication.
    parts = [partial_flash(q, ki, vi) for ki, vi in zip(k.chunk(2), v.chunk(2))]
    global_m = torch.maximum(parts[0][1], parts[1][1])
    scales = [torch.exp(m - global_m) for _, m, _ in parts]
    acc = sum(a * scale[:, None] for (a, _, _), scale in zip(parts, scales))
    z = sum(z_i * scale for (_, _, z_i), scale in zip(parts, scales))
    compare('Distributed attention (2 shards simulated on 1 GPU)', acc / z[:, None], expected)


if __name__ == '__main__':
    main()
