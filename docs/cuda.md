# CUDA C++ source verification

Select `backend='cuda'` on `check` or `generate`. The default is still `'triton'`. The PyTorch side, proof checker, model-provider interface and four verdicts are shared. Use a trusted `clang++` on `PATH` with CUDA-language JSON AST support (tested with Apple Clang 21). No CUDA toolkit or GPU is needed for verification. `python3 -m examples.cuda` demonstrates an offline wrong proposal and repair.

## Scope

Pass one ASCII `[extern "C"] __global__ void` function of at most 12,000 characters and 700 lexical units (words and punctuation after the function prefix, excluding comments). Use one to eight `float*` inputs (optionally `const`, `__restrict__`), then a writable `float*`, then a 32-bit `int` or `unsigned` length. The abstract buffers must be contiguous, disjoint and sufficiently allocated. All input/output values are interpreted as exact mathematical values, **not** floating-point machine arithmetic. Built-in launch coordinates have their normal meanings. The launch is an assumption, not extracted from a host program.

For 2–4 independently guarded outputs per lane, see [unrolled pointwise layouts](ir.md#try-unrolling). The following describes the default one-output launch.

**Pointwise.** Flat arrays of length `1 <= n <= 2147482624`. Launch `<<<ceil(n/block), block>>>`, Y/Z extents one. `block` is the API's tile size (default 128). Use `blockIdx.x * blockDim.x + threadIdx.x`, permitting typed index temporaries, commuted multiplication/addition, `int`/`unsigned` and `const`. Select exactly the live lanes with `if (i < n) { ... }` or `if (i >= n) return; ...` or reversed comparisons. No array reads before the guard. Inside it use fresh `float` temporaries, `input[i]`, `+ - *`, unary minus, integer constants 0–32767 (also integer-valued `f` literals), and one final `out[i] = ...`. No other stores, mutation, pointer arithmetic, narrowing, helper calls or control flow. The same expression IR, exact integer counterexample probes and Lean pointwise coverage/uniqueness and polynomial proofs used for Triton apply to the CUDA thread model.

## Synchronized block reductions and RMSNorm

`examples/cuda_fixed.cu` contains the complete standalone kernels, and `examples.cuda.CASES` pairs each definition with its PyTorch reference. The PyTorch grammar and arithmetic assumptions are the same as for [row reductions](triton.md#row-reductions-and-rmsnorm). Use contiguous `X[M,N]`, optional per-column `W[N]`, fresh `Out[M]` (scalar reduction) or `Out[M,N]` (RMSNorm), then `int N`. Launch `<<<M, block>>>` with `block` matching the literal shared array size, a power of two from 32 to 1024. `M >= 1`, `1 <= N <= block`, `M*N + block <= 2^31`. Setting `width` specializes the theorem to that width. Input loads without a mask require explicit `width=block`.

```cuda
extern "C" __global__ void row_sum(const float* x, float* out, int n) {
    __shared__ float buf[128];
    int t = threadIdx.x;
    int i = blockIdx.x*n + t;
    float a = t < n ? x[i] : 0.0f;
    buf[t] = a;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (t < s) buf[t] += buf[t+s];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = buf[0];
}
```

For mean divide by `n`, not padded block size. For squares initialize `buf[t] = a*a;`. For weighted RMSNorm also take `const float* w` before `out`, and replace the last `if` with `if (t < n) out[i] = a * rsqrtf(buf[0] / n + 1e-5f) * w[t];`. Use `f` literals for a positive decimal epsilon. Both `check` and `generate` select this grammar from the PyTorch reference. Fresh temporaries, commuted index arithmetic, reversed comparisons, a `>> 1` initial stride, `/= 2` updates, equivalent explicit additions and regrouped RMS products are accepted. Other arbitrary loops, atomics, warp shuffles, inter-block communication and multi-tile rows are not.

`kernelproof/cuda_rows.py` tracks declaration identities and values, including the loading phase, per-lane initialization, a uniform loop with one lower-half update and an unconditional barrier every iteration, and the final output phase. `kernelproof/cuda_tree.lean.in` models **each halving stage**, not a sum oracle. `stageBounds` proves by recursion that the shared indices are in bounds and that distinct active threads' reads and writes are disjoint in each stage. `stageSum` and `treeSum` prove by induction that reduction of the power-of-two block equals the sum of its initialized entries. Padding and the row proof then connect that result to the requested scalar or normalization. `correct` identifies the unique writer (thread zero per block for scalar results). The model assumes private per-block scratch, that all participating threads execute each step, and that each checked barrier publishes a complete snapshot before the next step. This rules out conflicts in the modeled tree; it is not a CUDA memory-model proof for arbitrary concurrent programs.

### Alternative: single-owner fold

With the same row contract, replace the halving loop **after** the initial barrier with:

```cuda
if (t == 0) {
    float total = 0.0f;
    for (int j = 0; j < n; ++j) total += buf[j];
    buf[0] = total;
}
__syncthreads();
```

The upper bound may be `n`, `blockDim.x` or the exact block size. All other threads must reach the second barrier before anyone consumes the shared result. The [scratch IR](ir.md#row-reduction-schedules) checks ownership and phase ordering; the serial proof uses the actual loop span, not the tree proof. This is an alternative implementation for verification, not a performance recommendation. See [the complete RMSNorm example](../examples/serial.py) or run `python3 -m examples.serial`. The GPU smoke tests below exercised the original tree, **not** this new schedule.

## Trust and execution boundary

`kernelproof/cuda.py` screens input before invoking Clang: no line splices, trigraphs, preprocessor directives or digraph directives, imports, header names, arbitrary strings, compiler builtins or unrecognized reserved identifiers. Comments are removed before the sanitized text is sent over stdin. Clang runs in CUDA syntax-only mode via `-cc1`, with a fixed minimal declaration prelude, no standard or builtin includes, a fresh working directory, a minimal environment and a timeout. It does **not** invoke a linker, emit executable code, run the user function, invoke nvcc or use the GPU. Invalid syntax and unsupported AST shapes are rejected. A missing tool gives `inconclusive`, never a proof.

Clang, this restricted frontend and its lowering to the mathematical model are trusted; the frontend checks typed declaration identities, expressions, guards, indexing and all effects. Only constrained structured data reaches the proof templates. This is not a proof about compiler code generation, all C++ features, actual launch resources, pointer validity, IEEE arithmetic, the GPU memory implementation or arbitrary race freedom. As with any native parser, use OS isolation and resource limits for hostile multi-tenant workloads; the source filter and timeout are not an OS sandbox.

## Optional execution smoke test

`examples/cuda_gpu.py` is a separate **execution** path for the reviewed fixed `examples/cuda_fixed.cu` only. On a trusted Linux CUDA machine with nvcc and PyTorch, review both files before running `python examples/cuda_gpu.py`. It compiles the fixed harness in a temporary directory. It never accepts user/model source. Do not replace the file with generated code. The host switch, negative control and all kernels were manually reviewed before the run.

[GPU output and hashes](../evidence/cuda_gpu.txt): one RTX A6000, PyTorch 2.4.1+cu124, nvcc 12.4.131, FP32, 128 threads, five rows of widths 1, 37 and 128 including zero/tiny rows. All 15 positive comparisons passed at `rtol=atol=2e-5`, tail canaries stayed intact, and the deliberate `+` rather than `-` variant disagreed at all three sizes. These comparisons are separate from the checker; a kernel running successfully is not evidence of a Lean proof.
