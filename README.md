# KernelProof

Verify **Triton and CUDA C++ kernels** against PyTorch reference code with **Lean 4**. KernelProof compares source code under exact arithmetic without executing either program.

- **`check`** takes two source strings and returns a verdict, with a replayable proof or a concrete counterexample when available.
- **`generate`** asks a model for a kernel, sends it feedback from `check`, and returns code only after verification succeeds.

[Quickstart](#quickstart) · [Coding agents](AGENTS.md) · [Verify a kernel](#verify-a-kernel) · [New operations](#verify-a-new-operation) · [Verification levels](#verification-levels) · [Generate a kernel](#generate-a-kernel) · [Supported kernels](#supported-kernels) · [Two one-character bugs](#two-one-character-bugs) · [Proof scope](#proof-scope)

## Quickstart

Start with **Python 3.11+** and [elan](https://github.com/leanprover/elan), the Lean toolchain manager. Verification runs on CPU without PyTorch, Triton, a CUDA toolkit, or an LLM account. CUDA C++ checking also requires `clang++` with CUDA AST support.

```sh
git clone https://github.com/ahmadmustafaanis/KernelProof.git
cd KernelProof
elan toolchain install leanprover/lean4:v4.37.1  # if not already installed
python3 -m examples.demo
```

The demo checks three variants and prints `disproved`, `unsupported`, then `proved`. Run the examples from the repository root, or [install the library in another project](docs/usage.md#set-up).

**Using a coding agent?** [AGENTS.md](AGENTS.md) includes a runnable offline repair and proof-replay workflow. For your own files, `python3 -m kernelproof check reference.py kernel.py --proof result.lean` prints one JSON verdict. [CLI options and exit codes](docs/usage.md#file-cli-for-agents).

## Verify a kernel

The reference computes `(x + y) * (x - y)`. The Triton kernel computes `x² - y²`. Are they equivalent?

```python
from kernelproof import check

reference = 'def difference(x, y): return (x + y) * (x - y)'
kernel = '''@triton.jit
def difference(X, Y, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X + i, mask=i < N, other=0)
    b = tl.load(Y + i, mask=i < N, other=0)
    tl.store(Out + i, a * a - b * b, mask=i < N)
'''

result = check(reference, kernel)
print(result.status)  # proved

wrong = kernel.replace('a * a -', 'a * a +')
print(check(reference, wrong).witness)  # x=[1], y=[1]: expected 0, got 2
```

For [CUDA C++](docs/cuda.md), pass a `__global__` function as the second string and set `backend="cuda"`. Both APIs default to `backend="triton"`.

| `result.status` | What it means |
|---|---|
| `proved` | Lean checked equality under `result.assumptions`. Replay `result.proof` independently. |
| `disproved` | An exact calculation found an input where the outputs differ. Inspect `result.witness`. |
| `unsupported` | The source falls outside the accepted patterns. This does **not** establish a bug. |
| `inconclusive` | No counterexample or accepted proof, for example because Lean timed out. |

## Verify a new operation

You can submit a **new formula without registering its name or writing a proof**. KernelProof lowers the reference and kernel into separate graphs of supported primitives: row-wise arithmetic, sums, means, broadcasting, absolute value and ReLU. The two graphs need not use the same number of reductions.

For example, `python3 -m examples.composition` verifies a PyTorch sum of squared differences against Triton and CUDA implementations that accumulate three separate sums. Lean checks the algebraic recombination, masking and output ownership. See the [accepted language and limits](docs/composition.md) before applying the result to your launch.

**Blind evaluation:** the [frozen verifier](evidence/heldout.md) proved 3 of 4 previously unseen implementations, found exact counterexamples for all 4 arithmetic mutations and returned `inconclusive` on one implementation. No verifier changes were made after seeing the challenges.

## Verification levels

`print(result.summary())` shows eight levels. Use `result.levels['L6'].metrics` for the numerical details or run `python3 -m examples.hierarchy`.

For the difference-of-squares example above, the exact identity holds but rounding matters:

| Level | Result |
|---|---|
| L1 Shape and layout | Checked against the declared contract |
| L2 Memory safety | Proved in Lean |
| L3 Parallel correctness | Unique output ownership proved in Lean |
| L4 Mathematical equivalence | Proved in Lean |
| L5 Bitwise equivalence | 14 of 32 ordinary FP32 samples differed |
| L6 Numerical accuracy | All 32 passed tolerance; max distance 53 ULP |
| L7 Numerical stability | 1 of 8 stress cases failed tolerance |
| L8 Determinism | Not checked without repeated outputs |

L5–L7 above are **rounded CPU model tests**, not GPU measurements or IEEE proofs. Automatic probes cover polynomial pointwise kernels. For any backend you can [supply captured outputs and repeat trials](docs/report.md). The existing exact verdict, CLI exit code and `generate` acceptance rule are unchanged.

## Generate a kernel

Try the repair loop offline. This example supplies two scripted responses instead of calling a model:

```python
from examples.demo import REFERENCE, WRONG, KERNEL
from kernelproof import generate

replies = iter([WRONG, KERNEL])
run = generate(REFERENCE, provider=lambda messages: next(replies), max_attempts=2)
print([step.result.status for step in run.trace])  # ['disproved', 'proved']
print(run.kernel)  # verified source, or None if no attempt succeeded
```

For live generation, [configure a model provider](docs/usage.md#use-a-model). The provider receives your reference source, prior candidates, and checker feedback. KernelProof never executes the proposed kernels.

## Supported kernels

For 2–4 independently guarded outputs per lane, set `items_per_lane` on `check` or `generate` and [adjust the launch grid](docs/ir.md). Try `python3 -m examples.unrolled`.

Each link describes the accepted source patterns, shapes, and launch assumptions. A dash means the backend doesn't support that operation yet.

| Operation | Triton | CUDA C++ |
|---|---|---|
| [Custom row expressions](docs/composition.md) | Masked tile with dependent sums | Single-owner counted scans |
| Fused pointwise arithmetic | [Masked 1D tiles](docs/triton.md) | [Guarded threads](docs/cuda.md) |
| Row sum, mean, sum of squares, RMSNorm | [One tile per row](docs/triton.md#row-reductions-and-rmsnorm) | [Shared tree or single-owner fold](docs/cuda.md#synchronized-block-reductions-and-rmsnorm) |
| RoPE and SwiGLU | [Adjacent pairs and gated activations](docs/nonlinear.md) | — |
| LayerNorm | [Two-pass population variance](docs/layer.md) | — |
| Tiled matrix multiplication | [2D grid with partial tiles](docs/matmul.md) | — |
| Online softmax | [Two streaming passes](docs/softmax.md) | — |
| FlashAttention and KV-shard merge | [One noncausal head, dimension 32](docs/flash.md) | — |

## Two one-character bugs

### FlashAttention: a full tile hides a bad mask

```diff
- scores = tl.where(j[None, :] < N, scores, float("-inf"))
+ scores = tl.where(j[None, :] <= N, scores, float("-inf"))
```

With 32 keys the tile is full. With 33, the extra `=` counts one padded key in the softmax denominator. For zero queries and keys and all-one values, the result drops from `1` to `33/34`.

### CUDA RMSNorm: a tolerance check hides a wrong epsilon

```diff
- out[i] = a * rsqrtf(buf[0] / n + 1e-5f) * w[t];
+ out[i] = a * rsqrtf(buf[0] / n + 1e-6f) * w[t];
```

For a row of three `2`s with weights `3`, the wrong kernel passes the FP32 tolerance check. KernelProof still finds an exact counterexample. Near zero, the error becomes obvious.

| RTX A6000 test | PyTorch | Correct kernel | Buggy kernel | Within tolerance? |
|---|---:|---:|---:|---|
| FlashAttention, 32 keys | 1.00000000 | 1.00000000 | 1.00000000 | Yes |
| FlashAttention, 33 keys | 1.00000000 | 0.99999994 | 0.97058827 | No |
| RMSNorm, `x = 2` | 2.99999642 | 2.99999619 | 2.99999952 | Yes |
| RMSNorm, `x = 0.001` | 0.90453404 | 0.90453404 | 2.12132025 | No |

**Why the verdicts differ:** the [FlashAttention mutation](examples/flash_tail_bug.py) is `unsupported`: the source checker rejects `<=` before Lean runs. The [GPU test](evidence/README.md#one-character-flashattention-negative-control) demonstrates the error. The [RMSNorm mutation](examples/cuda_epsilon_bug.py) is `disproved` by exact arithmetic even when the [GPU comparison](evidence/cuda_epsilon.txt) passes at `rtol=atol=2e-5`.

## Proof scope

Lean checks the translated mathematical models under explicit assumptions. The source translators are trusted. A proof does **not** guarantee bitwise floating-point agreement, correct compiler output, or real multi-GPU communication. GPU comparisons are separate tests on selected inputs.

[Setup, API examples and proof replay](docs/usage.md) · [What Lean checks and what it trusts](docs/verification.md) · [Triton test results](evidence/README.md) · [CUDA test results](evidence/cuda_gpu.txt)
