# Single-head FlashAttention and KV-sharded attention

```python
from examples.advanced import CASES
from kernelproof import check

for name in ('FlashAttention', 'Distributed attention'):
    result = check(*CASES[name])
    assert result.verified, result.message
    print(result.assumptions)
```

These are the source strings from `examples/advanced_gpu.py`. Verification neither imports the GPU modules nor runs the proposals. The two cases have different reference, kernel and theorem entry points.

## Scope

* One noncausal head, no dropout, bias or user mask. Contiguous finite `Q[M,32]`, `K[N,32]`, `V[N,32]`, fresh `Out[M,32]`, disjoint buffers. Positive M and N can span arbitrarily many tiles within `(max(M,N)+31)*32 <= 2^31`. Neither dimension must be a multiple of 32. No `width` specialization; `D=BM=BN=32` independently of the API's `block` setting.
* Launch `(ceil(M/32),)` with positional `Q,K,V,Out,Max,Sum,M,N,D,BM,BN,PARTIAL`; the last four parameters are `tl.constexpr`. In local mode `PARTIAL=False`, `Max` and `Sum` are unused. In distributed mode `PARTIAL=True`, both are fresh contiguous `[M]` buffers and `Out` holds unnormalized numerators.
* Distributed mode assumes replicated queries, one or more participants with equal positive local N, an initialized synchronous group and successful allocation/communication. All-gather followed by concatenation preserves rank order and the pairing of K and V. MAX and SUM all-reduces are exact elementwise operations. The proof does not establish a communication protocol, device synchronization, collective implementation, memory capacity or global gather index limits.
* Exact real arithmetic, not floating-point GPU behavior. Lean uses an ordered field, a positive (hence nonzero) exponential `E` with `E(x-y) * E(y) = E(x)`, and a shared scalar interpreted as `1/sqrt(32)`. The scaling identity works for any finite pivot, so no order properties of the finite maximum or derivation of the square root are needed. Negative infinity is a distinct sentinel; subtracting a finite shift from it gives a zero exponential weight. No claims about rounding, overflow of floating-point values, stability or compilation.

## What Lean checks

`kernelproof/flash.lean.in` proves `safety` for either dimension: every launched address, including padded offsets, fits the signed index bound. The row mask is equivalent to validity of the flat address. Every logical element has a unique program (or loop iteration), lane and head coordinate, and every statistics row has a unique owner.

For each active query, `item` forms the 32-term scaled dot with each key, paired with its value vector. The direct reference `sdpa` takes the sum of individual softmax probabilities times values. The kernel instead streams tiles. On each iteration it updates the maximum, rescales old accumulators by `E(old - new)`, then adds a shifted tile sum. One state parameterized by a function `f` represents both `f = 1` (denominator) and `f = value[d]` (every numerator coordinate). The initial maximum is negative infinity and both accumulators start at zero.

`finitePivot` proves each nonempty tile provides a finite shift. `extendTile` proves the contribution of all 32 lanes, including masked zeros, extends the logical prefix exactly. `invariant` then proves by induction on tiles that for **any** finite shift `g`, the rescaled accumulator times `E(g)` is the direct sum of `E(score) * f` through `min(32*t, N)` keys. `weighted` connects the resulting ratio to the direct softmax product. Positivity gives a nonzero denominator, not just equality under totalized field division.

`flash_local.lean.in` concludes equality for the normalized store. `flash_merge.lean.in` instead folds the local maxima, rescales the two statistics on every rank and sums them. `merge` proves by induction over ranks that these sums times `E(global_max)` equal the direct sums over the concatenated key/value rows. The final theorem proves the merged denominator is nonzero and the quotient equals gathered SDPA.

## Trusted lowering

`kernelproof/flash.py` recognizes a closed language. It checks the singleton batch/head insertion and removal, positional input roles, layout, broadcasts, strict masks, dot precision flags, reductions, state dependencies across iterations, normalized versus partial stores and (for distributed mode) allocations, launch arguments, collectives and in-place mutations. Renaming, pure temporaries, independent assignment reordering, some commuted arithmetic, split address expressions, keyword masks/axes and a specialized final store path are supported. Unknown statements and unsupported variants are rejected, not treated as counterexamples. See `tests/test_flash.py`.

The recognizer and mathematical interpretation of the primitives are trusted, including the reduction of masked loads to the active items, exact dot products, broadcasting, MAX, sentinel arithmetic, fresh allocation and collective semantics. They are not implementations of Python, PyTorch or Triton in Lean. Accepted dataflows select fixed Lean definitions; no input source fragments are inserted into the certificates.
