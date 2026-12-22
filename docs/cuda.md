# CUDA C++ source verification

Select `backend='cuda'` on `check` or `generate`. The default is still `'triton'`. The PyTorch side, proof checker, model-provider interface and four verdicts are shared. Use a trusted `clang++` on `PATH` with CUDA-language JSON AST support (tested with Apple Clang 21). No CUDA toolkit or GPU is needed for verification. `python3 -m examples.cuda` demonstrates an offline wrong proposal and repair.

## Scope

Pass one ASCII `[extern "C"] __global__ void` function of at most 12,000 characters. Use one to eight `float*` inputs (optionally `const`, `__restrict__`), then a writable `float*`, then a 32-bit `int` or `unsigned` length. The abstract buffers must be contiguous, disjoint and sufficiently allocated. All input/output values are interpreted as exact mathematical values, **not** floating-point machine arithmetic. Built-in launch coordinates have their normal meanings. The launch is an assumption, not extracted from a host program.

**Pointwise.** Flat arrays of length `1 <= n <= 2147482624`. Launch `<<<ceil(n/block), block>>>`, Y/Z extents one. `block` is the API's tile size (default 128). Use `blockIdx.x * blockDim.x + threadIdx.x`, permitting typed index temporaries, commuted multiplication/addition, `int`/`unsigned` and `const`. Select exactly the live lanes with `if (i < n) { ... }` or `if (i >= n) return; ...` or reversed comparisons. No array reads before the guard. Inside it use fresh `float` temporaries, `input[i]`, `+ - *`, unary minus, integer constants 0–32767 (also integer-valued `f` literals), and one final `out[i] = ...`. No other stores, mutation, pointer arithmetic, narrowing, helper calls or control flow. The same expression IR, exact integer counterexample probes and Lean pointwise coverage/uniqueness and polynomial proofs used for Triton apply to the CUDA thread model.

## Trust and execution boundary

`kernelproof/cuda.py` screens input before invoking Clang: no line splices, trigraphs, preprocessor directives or digraph directives, imports, header names, arbitrary strings, compiler builtins or unrecognized reserved identifiers. Comments are removed before the sanitized text is sent over stdin. Clang runs in CUDA syntax-only mode via `-cc1`, with a fixed minimal declaration prelude, no standard or builtin includes, a fresh working directory, a minimal environment and a timeout. It does **not** invoke a linker, emit executable code, run the user function, invoke nvcc or use the GPU. Invalid syntax and unsupported AST shapes are rejected. A missing tool gives `inconclusive`, never a proof.

Clang, this restricted frontend and its lowering to the mathematical model are trusted; the frontend checks typed declaration identities, expressions, guards, indexing and all effects. Only constrained structured data reaches the proof templates. This is not a proof about compiler code generation, all C++ features, actual launch resources, pointer validity, IEEE arithmetic, the GPU memory implementation or arbitrary race freedom. As with any native parser, use OS isolation and resource limits for hostile multi-tenant workloads; the source filter and timeout are not an OS sandbox.

## Optional execution smoke test

`examples/cuda_gpu.py` is a separate **execution** path for the reviewed fixed `examples/cuda_fixed.cu` only. On a trusted Linux CUDA machine with nvcc and PyTorch, review both files before running `python examples/cuda_gpu.py`. It compiles the fixed harness in a temporary directory. It never accepts user/model source. Do not replace the file with generated code. The host switch, negative control and all kernels were manually reviewed before the run.

[GPU output and hashes](../evidence/cuda_gpu.txt): one RTX A6000, PyTorch 2.4.1+cu124, nvcc 12.4.131, FP32, 128 threads, five rows of widths 1, 37 and 128 including zero/tiny rows. All 15 positive comparisons passed at `rtol=atol=2e-5`, tail canaries stayed intact, and the deliberate `+` rather than `-` variant disagreed at all three sizes. These comparisons are separate from the checker; a kernel running successfully is not evidence of a Lean proof.
