# Verifying an operation nobody registered

An operation name is not a proof rule. If the calculation fits the **row expression language** below, submit its ordinary PyTorch definition and Triton or CUDA C++ source to `check`. There is no registration, rule per formula, or user-written Lean. The two programs may use different numbers of reductions and different intermediate values.

```python
from kernelproof import check
from examples.composition import REFERENCE, TRITON, CUDA

for backend, kernel in [('triton', TRITON), ('cuda', CUDA)]:
    result = check(REFERENCE, kernel, backend=backend, block=128)
    print(result.status, result.assumptions)
    assert result.verified, result.message
```

Run `python3 -m examples.composition` from the checkout for both positive and negative cases. The [example](../examples/composition.py) computes `sum((x-y)**2)` in the reference but accumulates `sum(x*x)`, `sum(y*y)` and `sum(x*y)` separately in the kernels. Lean proves the decomposition for symbolic row counts and widths. The checker also finds a concrete counterexample if you flip the sign of the cross term.

## Primitive language

* 1–8 contiguous, equal-shaped matrix inputs `[M,N]`, in positional order. One fresh contiguous output `[M]` or `[M,N]`. Disjoint buffers; `M >= 1`, `1 <= N <= block`, `M*N + block <= 2^31`. The caller must launch one program or CUDA block per row. `block` is 32, 64, 128, 256, 512 or 1024. Optional `width` restricts the proof to one `N`; otherwise **all** widths in range are covered. `items_per_lane` must be 1.
* Exact ordered-field arithmetic, not hardware floats. Use `+`, `-`, `*`, unary minus, small integer constants (absolute value ≤32767), squares, absolute value and positive part (ReLU). Divide by logical column count for means. Inputs have no implicit channel/weight interpretation.
* Each reduction consumes a matrix and returns one scalar per row. Reductions can be combined, used in later reductions or broadcast back over columns. The output must depend on a reduction in the PyTorch graph. Arithmetic on two `[M]` results is valid; combining a `[M]` result directly with `[M,N]` is not row-wise broadcasting. Use `keepdim=True` to get `[M,1]` before broadcasting. Do not return `[M,1]` directly.
* **PyTorch:** one undecorated function, positional parameters, fresh local assignments, one final return. Use `torch.sum`, `torch.mean` or tensor methods on axis `1` or `-1` with optional literal `keepdim`. Also supports `torch.add/sub/mul`, `.square()`, `**2`, `torch.abs` and `torch.relu`. No mutation, imports, launcher or arbitrary slicing.
* **Triton:** `@triton.jit` and arguments `inputs..., Out, N, BLOCK: tl.constexpr`. With `r = tl.program_id(0)`, `j = tl.arange(0, BLOCK)` and `live = j < N`, read each input via `tl.load(X + r*N + j, mask=live, other=0)`. Positional masks and zero fills, index aliases and regrouping are allowed. Use `tl.sum(vector, axis=0)`, `/ N`, `tl.abs` and `tl.maximum(value, 0)`. End with a single `tl.store(Out+r, scalar)` or `tl.store(Out+r*N+j, vector, mask=live)`. No control flow or rebinding.
* **CUDA C++:** one `[extern "C"] __global__ void` with `const float*` inputs, `float*` output and `int n`. `grid=(M,1,1)`, `blockDim=(block,1,1)`. Let `int row=blockIdx.x;` and guard with `if (threadIdx.x != 0) return;` or an owner-only `if (threadIdx.x == 0) { ... }`. Initialize `float` accumulators directly to zero. In `for (int j=0; j<n; ++j)` scans, read `X[row*n+j]` and update each accumulator once via `+=`. Independent sums may share a scan. Only **completed** sums can feed later expressions or scans. Use explicit types, `fabsf`, `fmaxf(value,0.0f)`, and floating-point `/ n`, not integer division. Finish with `Out[row] = scalar;` or a final separate counted loop storing `Out[row*n+j] = vector_expression;`. This single-owner schedule illustrates correctness, not high performance.

**Padding is an obligation, not an assumption.** Zero-filled loads alone do not suffice when the mapped expression is nonzero at zero or uses a broadcast scalar. For instance, `sum(x+1)` on three zeros in a 32-lane tile should be 3, not 32. Use `tl.sum(tl.where(live, x+1, 0), axis=0)`. A `where` around an unguarded memory read cannot make it safe.

## What gets proved

1. The [PyTorch](../kernelproof/graph_python.py), [Triton](../kernelproof/graph_triton.py) and [CUDA](../kernelproof/graph_cuda.py) front ends check every statement, including unused accesses. The [typed graph](../kernelproof/graph.py) carries shape information, reduction dependencies, conditional zeroing, input slots and the output effect. Kernel selection is fixed by the reference grammar before evaluating the candidate. The original single-input sum/mean/square and RMSNorm grammar retains its specialized schedules. Pointwise and other dedicated backends also remain available. There is no second attempt with a weaker grammar after a candidate is rejected.
2. Independent exact evaluation uses the original expressions with small rational inputs and the actual padded versus logical extents. An unequal output yields a witness. Passing all probes says nothing conclusive.
3. For each fold the [generator](../kernelproof/graph_proof.py) proposes a decomposition into sums of products of lane values (moments) multiplied by row-dependent coefficients. It emits the original reference and physical computations separately. Lean proves every proposed identity by induction on a prefix, discharges inactive-lane or serial iteration obligations and rewrites dependent folds in order. Width division is justified by positivity in an ordered field. Absolute value and ReLU have explicit conditional definitions.
4. `safety` proves address bounds. `correct` uses the coverage lemma, unique ownership and the equality of **stored** and **reference** expressions. The CUDA map theorem records both the owner thread and loop iteration. Inspect `result.proof` or use `python3 -m kernelproof check ref.py candidate.py --proof out.lean` and `lean out.lean`.

## Limits and failure modes

This is not general C++ equivalence. The parser and source-to-graph translation are trusted, not proved. The proof does not cover a compiler, GPU performance, IEEE rounding or arbitrary index maps. Unsupported examples include data-dependent indexing, unrecognized intrinsics, scans with recurrent dependencies, arbitrary loops and general multi-block reductions. The [reported levels](report.md) keep numerical observations separate; no automatic floating-point simulation is inferred for these graphs.

Bounds: 12,000 ASCII characters per source, 600 Python AST nodes or the [CUDA lexical limits](cuda.md), 256 nodes per expanded expression, six distinct live sums per graph, 32 expanded products per sum, 8,000 characters per normalized expression and 80,000 for generated definitions. Exceeding a grammar or expansion limit is `unsupported`. The Lean timeout is 20 seconds; a failed proof is `inconclusive`, not a pass. Nonlinear rearrangements and algebraic identities outside the proof strategy may remain inconclusive even when correct.

## Independent acceptance protocol

Freeze this grammar and verifier before requesting challenges. Two fresh authors, one per kernel language, receive only the grammar and protocol, not implementation, examples, tests or each other's responses. Each supplies a new scalar-output pair with different reduction decompositions, a dependent matrix-output pair using broadcast, and one arithmetic mutation per pair. No feedback until all sources are fixed. Use `block=64`, no fixed width. Evaluate all first attempts on both the old `5e13aa1` baseline and the frozen checker. Record failures too. Require at least one new, differently decomposed operation proved per backend plus a dependent broadcast proof; all mutations must fail to verify. Replay all positive certificates independently with Lean. Do not modify verifier code after seeing the submissions. This is an out-of-sample **functional test within the documented grammar**, not an estimate of coverage over production code.
