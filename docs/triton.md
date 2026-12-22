# Triton source guide

This guide covers the basic pointwise and single-tile row backends. For other layouts see [RoPE and SwiGLU](nonlinear.md), [LayerNorm](layer.md), [tiled matmul](matmul.md), [online softmax](softmax.md) and [streaming and distributed attention](flash.md). For CUDA C++ use the [CUDA guide](cuda.md).

## Common requirements

- Supply one ASCII function per source string, without imports or a launcher. Use ordinary positional parameters, fresh single-name assignments, no defaults, rebinding, mutation, branching or loops. The checker assumes the standard `torch`, `triton` and `tl` bindings. Only the kernel has a decorator, `@triton.jit`.
- Pass input pointers in reference parameter order, then a fresh output pointer, `N`, and `BLOCK: tl.constexpr`. Use contiguous disjoint buffers with sufficient allocation, stable inputs and valid pointer bases. The **caller** supplies the correct grid; the checker does not inspect the launcher for these backends.
- `block` is 32, 64, 128, 256, 512 or 1024 (default 128). Launch with `BLOCK` equal to the checked `block`. Recheck after changing it. Both `check` and `generate` accept the same `block` and `width` options.
- Limits for these two backends: 12,000 characters and 600 Python AST nodes per string. Pointwise arithmetic also has a 128-node limit per expanded value. Unsupported patterns fail closed, even if mathematically correct.

## Pointwise arithmetic

For 2–4 independently guarded outputs per lane, see [unrolled pointwise layouts](ir.md#try-unrolling). The following describes the default one-output launch.

Use 1–8 equal-length 1-D tensors, `1 <= N <= 2147482624`. The assumed launch is `kernel[(triton.cdiv(N, BLOCK),)](*inputs, out, N, BLOCK=BLOCK)`.

The reference returns a tensor expression using `+`, `-`, `*`, unary minus and integer literals 0–32767. Positional `torch.add`, `torch.sub` and `torch.mul` are allowed with a tensor first argument. No broadcasting except scalar arithmetic. The [difference-of-squares example](usage.md#check-a-triton-kernel) shows a nontrivial rewrite.

Use `i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)` and `mask = i < N`. `tl.program_id(axis=0)`, temporaries and reversing the operands of the index multiplication or addition are allowed. Every read must be `tl.load(input_ptr + i, mask=mask)`, optionally with `other=0`. End with exactly one `tl.store(output_ptr + i, value, mask=mask)`. There are no output reads, atomics or cross-lane operations, so inactive lanes cannot influence stored values.

## Row reductions and RMSNorm

Here `N` is the logical row width, **not** the total number of elements. Use `X[M,N]`, optional `W[N]` and grid `(M,)`, one program per row. Require `M >= 1`, `1 <= N <= BLOCK` and `M*N + BLOCK <= 2^31`. Scalar reductions return `[M]`; RMSNorm returns `[M,N]`.

| Reference | Kernel value to store at `Out + row` |
|---|---|
| `torch.sum(x, dim=-1)` | `tl.sum(a, axis=0)` |
| `x.mean(dim=1)` | `tl.sum(a, axis=0) / N` |
| `torch.sum(x*x, dim=1)` | `tl.sum(a*a, axis=0)` |
| `torch.square(x).mean(-1)` | `tl.sum(a*a, axis=0) / N` |

Use `row = tl.program_id(0)`, `col = tl.arange(0, BLOCK)` and `a = tl.load(X + row*N + col, mask=col < N, other=0)`. The zero fill matters because **all** tile lanes participate in a reduction. The PyTorch axis is `1` or `-1`; `tl.sum` sees a 1-D tile, so its axis is `0`. The reference supports function and method forms of `sum` and `mean`. Omit `keepdim` or use `False` for scalar outputs. Only a single tile may contribute to each row.

### Weighted RMSNorm

Use an explicit mean square with `keepdim=True`, not `torch.nn.functional.rms_norm`. Apply a positive decimal epsilon, then divide by `torch.sqrt` or multiply by `torch.rsqrt`. The Triton equivalents are `tl.sqrt` and `tl.rsqrt`. The weight is optional; for unweighted normalization omit the parameter, weight load and multiplication. No bias or centering.

```python
from kernelproof import check, generate

ref = '''def rms(x, w):
    ms = torch.mean(x*x, dim=-1, keepdim=True)
    return x / torch.sqrt(ms + 1e-5) * w
'''
kernel = '''@triton.jit
def rms_kernel(X, W, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    i = row*N + col
    mask = col < N
    a = tl.load(X + i, mask=mask, other=0)
    w = tl.load(W + col, mask=mask, other=0)
    ms = tl.sum(a*a, axis=0) / N
    inv = tl.rsqrt(ms + 1e-5)
    tl.store(Out + i, a * inv * w, mask=mask)
'''
assert check(ref, kernel).verified  # every width from 1 through 128
wrong = kernel.replace('/ N', '/ BLOCK')
print(check(ref, wrong).witness)  # unequal squared outputs at N=3
answers = iter([wrong, kernel])
run = generate(ref, provider=lambda messages: next(answers))
print([a.result.status for a in run.trace])  # disproved, proved
```

### Masked versus full-width rows

By default `width=None` means **every** width from 1 through `block`. Use strict `col < N` masks and `other=0` for both input and weight loads, and mask the RMSNorm store. Dividing by `BLOCK` instead of `N` changes means on partial tiles.

`width=37` specializes a proof to 37 columns. Only explicit `width=block` permits unmasked access, and then all row accesses must consistently use the masked or unmasked form. Do not reuse a full-width proof on a partial row.

```python
from examples.rows import CASES
from kernelproof import check

ref, full = CASES['full']
assert check(ref, full).status == 'unsupported'
assert check(ref, full, width=128, block=128).verified
```

Find the actual source pairs in [rows_gpu.py](../examples/rows_gpu.py). `python3 -m examples.rows` reads the source without importing the GPU modules. See [how the proof handles padding and normalization](verification.md#what-lean-checks).
