# KernelProof

Check whether two **source strings** describe the same mathematical tensor operation, or ask a model to propose and repair a Triton or CUDA C++ kernel until Lean verifies it. Local, CPU-only verification, no runtime Python dependencies. This is a small verifier for a specified fragment, not a verifier for arbitrary Python or compiled GPU code.

Lean backends cover pointwise arithmetic, row reductions, RMSNorm, [RoPE and SwiGLU](docs/nonlinear.md), [LayerNorm](docs/layer.md), [tiled matrix multiplication](docs/matmul.md), [online softmax](docs/softmax.md) and [streaming attention and KV-shard merge](docs/flash.md). See the [operation matrix and GPU evidence](evidence/README.md) for the exact proof and execution scopes.

## Run from this directory

Use Python 3.11+ and Lean 4.37.1 on `PATH`. With [elan](https://github.com/leanprover/elan), install `leanprover/lean4:v4.37.1` if missing; the repo's `lean-toolchain` selects it without changing your default. No mathlib, GPU, PyTorch, Triton or model account needed to check or test.

```sh
lean --version
python3 -m examples.demo
python3 -m examples.rows
python3 -m examples.advanced  # check the advanced operation matrix
python3 -m examples.generation  # scripted repair + recorded Lor model proposal
lean examples/Difference.lean   # standalone proof replay
python3 -m unittest discover -s tests -v
```

For use in another project, `uv venv .venv && uv pip install .` installs the library into a local environment. Lean is a separate executable. With an elan shim the library requests the pinned version; with a direct binary ensure the version yourself.

## Custom CUDA C++

Keep Triton as the default, or pass `backend="cuda"` to either API. CUDA source checking also needs a trusted `clang++` with CUDA AST support on `PATH` (tested on Apple Clang 21), not a GPU or nvcc. [CUDA grammar, launch assumptions, proof boundary and GPU evidence](docs/cuda.md).

```python
from kernelproof import check, generate

ref = "def difference(x, y): return (x+y)*(x-y)"
source = """__global__ void diff(const float* X, const float* Y, float* Out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float a = X[i];
    float b = Y[i];
    Out[i] = a*a - b*b;
}"""
print(check(ref, source, backend="cuda", block=128))
bad = source.replace("a*a -", "a*a +")
print(check(ref, bad, backend="cuda").witness)  # [1], [1]: expected 0, got 2
answers = iter([bad, source])  # offline demo; substitute a chat provider below
run = generate(ref, backend="cuda", provider=lambda messages: next(answers))
print([a.result.status for a in run.trace])  # disproved, proved
```

CUDA also supports **one-block-per-row shared-memory reductions and RMSNorm**. These use a synchronized halving tree, not the Triton reduction implementation. The static checker rejects missing or divergent barriers and wrong reduction partners. The 128-thread example below handles widths 1 through 128, including partial rows.

```python
from examples.cuda import CASES
from kernelproof import check
ref, kernel = CASES['rms']  # also row_sum, row_mean, row_squares
result = check(ref, kernel, backend='cuda', block=128)
print(result.status, result.assumptions)
print(check(ref, kernel.replace('1e-5f', '1e-6f'), backend='cuda').witness)
```

Run `python3 -m examples.cuda` for all five CUDA pairs. To independently replay, run `python3 -m examples.certificates cuda_proofs --backend cuda` then `lean cuda_proofs/rms.lean`. Neither command runs the kernels.

## Check

```python
from kernelproof import check

reference = '''def difference(x, y):
    return torch.mul(x + y, x - y)
'''
kernel = '''@triton.jit
def difference_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    a = tl.load(X + offsets, mask=mask, other=0)
    b = tl.load(Y + offsets, mask=mask, other=0)
    tl.store(Out + offsets, a * a - b * b, mask=mask)
'''
r = check(reference, kernel, block=128)
print(r.status, r.message, r.assumptions)
if r.verified:
    from pathlib import Path
    Path('Difference.lean').write_text(r.proof, encoding='utf8')  # replay: lean Difference.lean
bad = check(reference, kernel.replace('a * a -', 'a * a +'))
print(bad.witness)  # x=[1], y=[1], expected 0, actual 2 at index 0
```

| `Result.status` | Meaning |
|---|---|
| `proved` | Lean checked safety, unique coverage and value equality under the contract. `proof` contains the complete replayable Lean file. |
| `disproved` | The translated programs disagree on the supplied exact witness in the exact model. This is a concrete calculation in Python, not a Lean proof of inequivalence. |
| `unsupported` | The recognizer could not establish the required form. Even a correct but differently written mask may be rejected. Not a counterexample. |
| `inconclusive` | No witness found and no accepted proof, e.g. missing Lean, timeout, tactic failure or unexpected axioms. |

Use `.verified`, not truthiness. `block` is part of the result; changing it requires a new check.

## FlashAttention: a one-character bug that passes at 32 keys

Change only the score mask, leaving the key and value loads safely masked:

```diff
- scores = tl.where(j[None, :] < N, scores, float("-inf"))
+ scores = tl.where(j[None, :] <= N, scores, float("-inf"))
```

With 32 keys, the tile is full and neither kernel visits index 32. With 33 keys, the second tile includes a padded lane at index 33. The extra `=` lets that lane contribute to the softmax denominator. For zero queries and keys and all-one values, the result drops from `1` to `33/34`.

| Keys | PyTorch | Correct Triton | Buggy Triton | Buggy vs. PyTorch |
|---:|---:|---:|---:|---|
| 32 | 1.00000000 | 1.00000000 | 1.00000000 | Pass |
| 33 | 1.00000000 | 0.99999994 | 0.97058827 | Fail |

**KernelProof returns `proved` for the original and `unsupported` for the mutation.** The source recognizer rejects `<=` before Lean runs. The [RTX A6000 comparison](evidence/README.md#one-character-flashattention-negative-control) supplies the counterexample, not Lean.

Reproduce both verdicts from the repository root without a GPU:

```python
from examples.advanced import CASES
from examples.sources import read_functions
from kernelproof import check

reference, correct = CASES['FlashAttention']
buggy = read_functions('flash_tail_bug.py')['flash_kernel']
print(check(reference, correct, block=32).status)  # proved
print(check(reference, buggy, block=32).status)    # unsupported
```

To run the [numerical comparison](examples/flash_tail_bug.py) with PyTorch and Triton on CUDA, use `python3 examples/flash_tail_bug.py`.

## Advanced examples and replay

```python
from examples.advanced import CASES
from kernelproof import check

for name, pair in CASES.items():
    result = check(*pair, block=64 if name in ('RoPE', 'SwiGLU', 'LayerNorm') else 32)
    print(name, result.status, result.assumptions)
```

To write all 13 certificates (including the separate masked and full-width RMSNorm cases) and recheck independently with the same Lean version:

```sh
python3 -m examples.certificates proofs   # must be a new directory
for file in proofs/*.lean; do lean "$file" || break; done
```

The attention backend targets single-head noncausal scaled dot-product attention with `D=BM=BN=32`; its tile sizes are fixed even when `block` is omitted. The distributed case admits a specific multi-function Python host protocol as well as the Triton kernel. It proves **mathematical shard merging**, not transport, scheduling, fault tolerance or multi-GPU execution. Use `result.assumptions` and the linked backend notes before applying any verdict.

## Generate

```python
from kernelproof import generate, ChatCompletions
from examples.demo import REFERENCE, WRONG, KERNEL

# Deterministic offline demonstration of the feedback path.
answers = iter([WRONG, KERNEL])
run = generate(REFERENCE, provider=lambda messages: next(answers))
print(run.reason, [a.result.status for a in run.trace])  # proved ['disproved', 'proved']
print(run.kernel)  # None unless the last candidate was proved
```

For real generation, supply a trusted callable `messages -> str`, or use a chat-completions endpoint you control. The following **sends your source** to a local server; substitute an installed model name. No server is started automatically.

```python
from kernelproof import generate, ChatCompletions

model = ChatCompletions(model='your-model', endpoint='http://127.0.0.1:11434/v1/chat/completions')
run = generate('def f(x,y): return x*x + 2*y', provider=model, max_attempts=4)
for step in run.trace:
    print(step.result.status, step.result.message, step.result.witness)
print(run.reason, run.kernel)
```

HTTPS endpoints accept `api_key=`; only send data to an authorized provider. The model sees the original source (including comments), block, prior candidates and verifier feedback. Providers are trusted Python code; model replies are **not**. The adapter requests up to 1500 tokens, limits response reads to 256 KB, disables redirects and defaults to a 60 s socket timeout (not an absolute deadline). Custom callables must enforce their own timeouts. `python3 -m examples.interactive` lets you relay the prompt to a chat model yourself and paste its response.

The loop prechecks the reference, selects an operation-specific prompt, proposes a complete candidate, calls the same `check`, then gives the model the offending line/constraint or witness and requests a full revision. It stops on proof, verifier inconclusiveness, invalid provider response/error or the attempt limit (default 3, allowed 1–10). `trace` stores each checked source and verdict, including failures. It does not benchmark, execute, or automatically deploy anything. Never `exec` model output; review source independently before use.

## Row reductions and RMSNorm

```python
from kernelproof import check, generate

reference = '''def rms(x, w):
    ms = torch.mean(x * x, dim=-1, keepdim=True)
    return x / torch.sqrt(ms + 1e-5) * w
'''
kernel = '''@triton.jit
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
'''
print(check(reference, kernel))  # all widths 1..128
wrong = kernel.replace('/ N', '/ BLOCK')
print(check(reference, wrong).witness)  # fails at N=3
answers = iter([wrong, kernel])
run = generate(reference, provider=lambda messages: next(answers))
print([s.result.status for s in run.trace])  # disproved, proved
```

For real generation use the same `provider=` interface above. The reference selects the row-specific model prompt. `width=` and `block=` are forwarded unchanged to every check. Direct examples of all supported reductions and both masked and unmasked RMSNorm are in `examples/rows_gpu.py`. `python3 -m examples.rows` reads their text without importing GPU packages.

- **Domain:** exact real arithmetic. `X` is contiguous `[M,N]`, optional `W` is `[N]`, `M >= 1`, `1 <= N <= BLOCK`, `M*N + BLOCK <= 2^31`. Caller launches one program per row, `grid=(M,)`, with the same disjoint allocation, parameter-order and block requirements as pointwise kernels. Output `[M]` for scalar reductions or `[M,N]` for RMSNorm. Default `width=None` quantifies over all admissible widths; `width=37` restricts the proof to `N=37`. Unmasked loads/stores require **explicit `width=block`** and must all be unmasked. Do not reuse a fixed-width proof at other widths.
- **Reduction grammar:** `torch.sum`/`torch.mean` or `.sum`/`.mean` over `dim=1` or `-1` of `x`, `x*x`, or `torch.square(x)`. No `keepdim` for the final scalar output. Use `tl.sum(vector, axis=0)` on the loaded 1-D row tile, divide by `N` for means, then `tl.store(Out + row, value)`. Active columns satisfy `col < N`; masked input and weight loads require `other=0`. Only the canonical addresses above are admitted. No multi-tile reductions.
- **RMSNorm grammar:** mean square with `keepdim=True`, positive decimal literal epsilon (e.g. `1e-5`), division by `torch.sqrt` or multiplication by `torch.rsqrt`, optional final weight. Use corresponding `tl.sqrt`/`tl.rsqrt` on the kernel side. Use the explicit formula, not `torch.nn.functional.rms_norm`. No bias or centering.
- **Proof:** `kernelproof/rows.py` recognizes roles, shapes, accesses, reduction summands, divisors, epsilon and factors. It normalizes factor order using exact commutativity. `rows.lean.in` defines recursive sums over logical elements versus a full reverse-order tile, proves by induction that zero padding and order reversal preserve the sum, and checks lane bounds and row address injectivity. `reduce.lean.in` and `rms.lean.in` connect the reduction to the actual store value and unique writer. `count n` embeds a natural width as repeated field addition. A shared function `root` represents square root, with `rsqrt` lowered to `1 / root`. The equality holds for **any** common `root` in the field model: it does not assume an RMSNorm or reduction identity, and it does not prove an implementation of square root. The real interpretation uses positive epsilon and the nonnegative mean square. No claims about an actual hardware reduction tree or approximate `rsqrt`.
- **Disproof:** for positive constant rows (`x=2`, `w=3` when present) the checker can compare squared outputs exactly as rational numbers without evaluating a floating square root. `constant_inputs` means every element of the named input has that value. Inequality of squares refutes equality. Failure to find a difference never establishes a proof.

## Pointwise contract and admitted source

- Inputs: 1–8 equal-length, contiguous one-dimensional tensors in positional order, `1 <= N <= 2147482624`. Fresh output, all buffers disjoint, stable inputs, valid pointer bases and sufficient allocation. Arithmetic is over an arbitrary commutative ring (e.g. exact integers or reals). **Not IEEE-754**, rounding, NaNs, promotion, casts, machine overflow, autograd or compiler behavior. The difference-of-squares rewrite can differ in floating point.
- Supply only one ASCII function per string, no imports, defaults, wrappers, or launcher. Assume `torch`, `triton`, `tl` denote the standard modules. Plain positional arguments, fresh single-name assignments, no rebinding, branching, loops, mutation or arbitrary calls. Limits: 12,000 characters, 600 AST nodes, 128 nodes per expanded value. No broadcasting except scalar integer arithmetic; integer literals 0–32767, unary minus, `+`, `-`, `*`. Reference may also use positional `torch.add/sub/mul` with a tensor first argument. Return one tensor. No reductions, matmul or transcendental functions.
- Kernel signature `@triton.jit` with input pointers, output pointer, `N, BLOCK: tl.constexpr`. **Caller must launch** `kernel[(triton.cdiv(N, BLOCK),)](*inputs, out, N, BLOCK=BLOCK)` with `BLOCK` equal to `check`'s `block` (32/64/128/256/512/1024, default 128). The launcher itself is not analyzed.
- Exactly `tl.program_id(0)` or `tl.program_id(axis=0)` times `BLOCK` plus `tl.arange(0, BLOCK)` (locals and reversed operand order allowed). Mask `offsets < N`. Every read must be `tl.load(input_ptr + offsets, mask=mask)` with optional `other=0`. Exactly one final `tl.store(output_ptr + offsets, value, mask=mask)`. No output reads, atomics, side effects or cross-lane operations. Masked-out lanes cannot influence stored results. Noncanonical addresses, misaligned masks, extra stores and omitted masks are rejected rather than guessed at.

## What is trusted

1. The trusted front ends in `kernelproof/` use Python ASTs for PyTorch and Triton and Clang CUDA ASTs for CUDA C++. Routing by operator name is only a hint; each backend validates the entire reference and candidate. The pointwise backend lowers arithmetic to an expression tree. The row, tile and attention backends also track shapes, loop state and effects as appropriate. Each checks **all** statements and memory operations, even unused loads. It recognizes index, lane and mask forms structurally; a different form cannot silently enter the canonical Lean model. This translator and its mapping to idealized PyTorch/Triton semantics are trusted, **not themselves formally verified**. The checker is not a compiler or a guarantee that supplied Python will compile. It never imports or evaluates source.
2. Pointwise, rotation, gate and single-tile row checks try bounded exact probes for a witness. Other backends reject unrecognized variants as unsupported rather than constructing counterexamples. Passing those probes never implies correctness. For pointwise proofs it instantiates `kernelproof/proof.lean.in` with block numerals, numbered inputs, literal integers and fixed operators only. No supplied names, code, tactics or model-provided proofs are spliced in. In the Lean model `xs j i` means input `j` at element `i`.
3. In the pointwise backend, `safety` proves the signed index bound for every launched lane, including tail lanes, and that active accesses are in range. `coverage` constructs the unique program/lane by division and remainder. `agreement` proves the polynomial identity. `correct` joins these to show every valid index has exactly one active writer storing the reference value. This is an extensional memory model, not a simulation of GPU instructions. Disjointness, the recognized access pattern and absence of other effects are essential.
4. Trust the local Python/Lean installations, template, process environment and Lean kernel. Lean runs in a fresh directory, with a 20 s timeout and warnings as errors. Both final theorem axiom reports must be present and limited to `propext`, `Classical.choice`, `Quot.sound`. Review the emitted certificate and replay it independently. Source caps and timeouts are defensive limits, not an OS sandbox for a hostile multi-tenant service.

## Design references

- [LARK](https://arxiv.org/abs/2611.02028): separate mathematical equivalence and memory behavior under exact arithmetic. Here the implementation is intentionally much narrower and the front end remains trusted.
- [VeriTile](https://github.com/VeriInfra-Lab/VeriTile): explicit distinction between mathematical and machine semantics. KernelProof uses its own small Lean model, not VeriTile's DSL.
- [Logos Research](https://www.logosresearch.ai/blog/verified-gpu-kernels/): deterministic translation and concrete counterexamples. Unlike that case study this library does not model Float32.
- [Anthropic, Building effective agents](https://www.anthropic.com/research/building-effective-agents): evaluator–optimizer with a clear independent criterion; here the verifier replaces a model judge. [OpenAI, Check an agent's work with outcomes](https://developers.openai.com/api/docs/guides/agents-api/sessions/outcomes): bounded evaluations, revision feedback and per-attempt verdicts. [Claude Agent SDK loop](https://platform.claude.com/docs/en/agent-sdk/agent-loop): explicit terminal reasons and turn limits. No agent SDK dependency or shell tools for model proposals.
