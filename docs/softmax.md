# Two-pass online softmax

`examples/advanced_gpu.py` contains the reference `softmax` and kernel `softmax_kernel`. The checker accepts their **source strings**, without importing GPU packages or running the functions. For example:

```python
from examples.advanced import CASES
from kernelproof import check

result = check(*CASES['Online softmax'], block=128)
assert result.verified, result.message
print(result.assumptions)
```

## Contract

* Finite contiguous rank-two input `X[M,N]`, fresh disjoint contiguous output of the same shape, positive dimensions, `M*N + BLOCK <= 2^31`. Launch one program per row, grid `(M,)`, positional arguments `X, Out, N, BLOCK`. `BLOCK` can be 32, 64, 128, 256, 512 or 1024. **N need not fit in one tile or divide BLOCK.** No `width` specialization.
* Exact ordered-field arithmetic, with the same exponential `E` on both sides. The proof takes `0 < E(a)` and `E(a-b) * E(b) = E(a)` as hypotheses. Negative infinity is a separate sentinel, below finite values, with zero exponential after subtracting a finite shift. No actual input is a sentinel. The finite maximum is a shared deterministic operation; algebraic correctness holds even for any finite-valued choice of shift.
* As elsewhere, the Python lowering and meanings of primitives are trusted. This is not a proof of Triton compilation, hardware behavior, IEEE rounding, fast exponentials, overflow/underflow of floating-point values or numerical stability. Masks suppress memory effects of inactive lanes. Reductions are mathematical folds, not a particular warp schedule.

## Proof

`kernelproof/softmax.lean.in` defines the reference as `E(x[j]) / sum_i E(x[i])` over exactly the logical row. The kernel instead starts with `(m,z)=(-inf,0)`. For each tile, it folds the maximum of the masked loads and sets

```text
r = max(m, tile_max)
z = z * E(m-r) + sum_l E(tile[l]-r)
m = r
```

`peak_finite` proves that a tile with an active first lane produces a finite new shift, even for the first tile. `append_tile` shows by induction over lanes that multiplying the shifted tile mass by `E(r)` extends the unshifted prefix by exactly the active elements. `invariant` then proves by induction over tiles that `z * E(m)` equals the prefix sum through `min(N, t*BLOCK)` after `t` tiles (the initial sentinel has weight zero). The last tile covers the row, and positivity of the unshifted sum proves `z` is nonzero. Field cancellation shows the second-pass store `E(x[j]-m)/z` equals the reference.

`safety` proves every launched tile starts inside the row, the computed offsets including masked tails fit the index bound, and every enabled load or store is in bounds. `correct` constructs the tile and lane for each output and proves address uniqueness across rows, tiles and lanes, nonzero denominator and agreement. Lean checks both theorems and reports their axiom dependencies.

## Accepted language

Use a single return of `torch.softmax(x, dim=-1)`, `torch.nn.functional.softmax(x, -1)` or `x.softmax(-1)`; dimension `1` also denotes the last axis here. The kernel uses a scalar `tl.full` initializer for each statistic followed by two `range(0, N, BLOCK)` loops. Both passes must use strict column masks and `float('-inf')` padding. Only the second loop may store, once at the end.

`kernelproof/softmax.py` tracks symbolic values through assignments, distinguishing old, newly updated and final statistics. It accepts renamed locals and pointers, temporary expressions, hoisted lane vectors, split or combined address calculations, keyword masks and axes, and some commuted operands. For example, saving the old maximum in a temporary permits updating `m` before `z`. Other control flow, unknown operations, arbitrary reassignments, invalid addresses, missing masks and unrecognized recurrences are rejected as unsupported, not reported as numerical counterexamples. Only validated integer tile constants are substituted into Lean. See `tests/test_softmax.py` for a second accepted implementation and rejection examples.
