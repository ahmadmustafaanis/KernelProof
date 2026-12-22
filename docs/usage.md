# Using KernelProof

Use `check` when you have a kernel and `generate` when you want a model to propose one. Both take **source strings**, not imported functions or tensors. Checking and proof replay run on CPU; you don't need PyTorch, Triton, nvcc, a GPU or a model account.

## Set up

Run these examples from the repository root with Python 3.11+ and Lean 4.37.1 on `PATH`. With [elan](https://github.com/leanprover/elan), install `leanprover/lean4:v4.37.1` if missing. The [toolchain file](../lean-toolchain) selects it without changing your default. KernelProof requests that version from elan even when installed elsewhere. If using a direct Lean binary, check its version yourself. No mathlib is required.

```sh
python3 --version
lean --version
python3 -m examples.demo
```

For use outside the checkout, `uv venv .venv && uv pip install .` installs the library locally. Select that environment in your project. Lean remains a separate executable. The `examples` modules below are part of the checkout, not the installed API.

For **CUDA C++** checking, also put a trusted `clang++` with CUDA JSON AST support on `PATH` (tested with Apple Clang 21). The default backend is `triton`.

## Check a Triton kernel

```python
from kernelproof import check

ref = '''def difference(x, y):
    return torch.mul(x + y, x - y)
'''
kernel = '''@triton.jit
def difference_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    a = tl.load(X + i, mask=mask, other=0)
    b = tl.load(Y + i, mask=mask, other=0)
    tl.store(Out + i, a*a - b*b, mask=mask)
'''
result = check(ref, kernel, block=128)
print(result.status, result.message, result.assumptions)
assert result.verified
bad = check(ref, kernel.replace('a*a -', 'a*a +'))
print(bad.status, bad.witness)  # disproved: x=[1], y=[1], expected 0, got 2
```

Use `result.verified`, not `if result:`. Inspect `result.assumptions` before applying a proof to your launch. A rejected source pattern (`unsupported`) or a failed proof search (`inconclusive`) is **not** a counterexample. See [verdicts and trust boundary](verification.md) and the [Triton grammar](triton.md).

## Generate and repair a CUDA kernel offline

This deterministic provider first returns a wrong kernel and then a correction. The loop uses the real checker both times.

```python
from kernelproof import check, generate

ref = 'def difference(x, y): return (x+y)*(x-y)'
source = '''__global__ void diff(const float* X, const float* Y, float* Out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float a = X[i];
    float b = Y[i];
    Out[i] = a*a - b*b;
}'''
assert check(ref, source, backend='cuda').verified
answers = iter([source.replace('a*a -', 'a*a +'), source])
run = generate(ref, backend='cuda', provider=lambda messages: next(answers))
print(run.reason, [a.result.status for a in run.trace])  # proved ['disproved', 'proved']
assert run.kernel == source
```

`run.trace` contains each checked `.source` and `.result`. `run.kernel` is `None` unless the last candidate was proved. For a Triton repair and recorded model response, run `python3 -m examples.generation`. See [CUDA C++](cuda.md) for shared-memory reductions, RMSNorm and the required launch shapes.

## Use a model

Supply a trusted Python callable `messages -> str` or the OpenAI-compatible `ChatCompletions` adapter. This example **sends your code to a server**. Start one yourself and substitute its installed model name; KernelProof does not start a server.

```python
from kernelproof import ChatCompletions, generate

model = ChatCompletions(model='your-model', endpoint='http://127.0.0.1:11434/v1/chat/completions')
run = generate('def f(x,y): return x*x + 2*y', provider=model, max_attempts=4)
for step in run.trace:
    print(step.result.status, step.result.message, step.result.witness)
print(run.reason, run.kernel)
```

- **Privacy:** the provider sees the reference including comments, block and width, previous candidates and verifier feedback. Use only authorized providers. For a remote server, use HTTPS and supply `api_key=` if required. Never `exec` model output, even after a proof.
- **Repair:** `generate` prechecks the reference, selects a backend-specific prompt, runs `check` with the same `backend`, `block` and `width`, then requests a complete revision after a rejection or counterexample. It stops on proof, inconclusive verification, provider failure/invalid response or the attempt limit (`max_attempts=3` by default; allowed 1–10). It does not benchmark or deploy kernels.
- **Limits:** the adapter requests at most 1,500 tokens, reads up to 256,000 response bytes, disables redirects and defaults to a 60-second socket timeout, not a wall-clock deadline. Custom providers must enforce their own timeouts.
- **Manual chat:** `python3 -m examples.interactive` prints a prompt. Relay it to a model yourself, paste only the proposal and finish with `.` on a line by itself.

## Run the operation matrix and tests

```sh
python3 -m examples.rows       # reductions, RMSNorm and a repair
python3 -m examples.advanced   # seven advanced Triton source pairs
python3 -m examples.cuda       # five CUDA pairs and a repair; requires clang++
python3 -m examples.unrolled   # two stores per lane, both backends
python3 -m examples.serial     # same CUDA RMSNorm, two different reductions
python3 -m unittest discover -s tests -v
```

For individual results at the same tile sizes as the GPU examples:

```python
from examples.advanced import CASES
from kernelproof import check

for name, pair in CASES.items():
    block = 64 if name in ('RoPE', 'SwiGLU', 'LayerNorm') else 32
    result = check(*pair, block=block)
    print(name, result.status, result.assumptions)
```

The [numerical comparisons](../evidence/README.md) are separate opt-in runs of fixed, reviewed GPU programs. These static examples do not launch them.

## Replay a proof

For any proved `result`, save `result.proof` as UTF-8 in a `.lean` file and run `lean` on that file. To replay the checked-in example or export the 13 Triton and 6 CUDA certificates (including serial RMSNorm), use **new directories**:

```sh
lean examples/Difference.lean
python3 -m examples.certificates proofs
python3 -m examples.certificates cuda_proofs --backend cuda
for file in proofs/*.lean cuda_proofs/*.lean; do lean "$file" || break; done
```

Exporting CUDA certificates needs Clang. Once exported, replay needs only Lean. Look for successful exit and both axiom reports; see [what replay establishes](verification.md#proof-replay).
