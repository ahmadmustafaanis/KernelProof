# Affine LayerNorm

`examples.advanced.CASES['LayerNorm']` supplies the two real source strings. For example, `check(*CASES['LayerNorm'], block=64)` covers every logical width from 1 through 64, including the 38-column GPU example. It does not specialize the proof to that input.

## Contract

* Reference: `torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps=...)` with positive explicit decimal epsilon. One input matrix, two parameter vectors, no broadcasting beyond sharing each vector across rows. The reference uses population variance (divide by D).
* Launch: `(X, W, B, Out, D, BLOCK: tl.constexpr)` in positional order. Contiguous, disjoint X and fresh Out of shape `[M,D]`, W and B of shape `[D]`, grid `(M,)`, M ≥ 1, 1 ≤ D ≤ BLOCK, M·D + BLOCK ≤ 2³¹. BLOCK is one of 32, 64, 128, 256, 512, 1024. Pointers and launch configuration are assumed valid.
* Exact real arithmetic, decimal literals interpreted as rationals, `rsqrt(z) = 1 / root(z)` with the same root function as the reference. The proof actually works over a Lean `Field` with total division and **any** shared root function. It does not rely on square-root identities or postulate that the two normalizations agree. It does not model rounding, floating-point reductions, hardware approximations, NaNs or infinities.

## Lowering and proof

`kernelproof/layer.py` is part of the trusted frontend. It checks a straight-line, single-assignment language, tracking address and expression roles rather than source spellings. For instance, both `X + (row*D + col)` and `X + row*D + col` index the matrix; the scale and bias must use `col` alone. All accesses use `col < D`. Only zero-filled loads, two axis-0 sums divided by D, a masked centered difference, reciprocal square root of variance plus matching epsilon, and a final masked affine store are admitted. Temporaries can be renamed, shared or inlined. Factor order and grouping in the affine product are preserved in Lean. Extra effects, unsupported syntax, and unrecognized formulas are rejected, not disproved. Source code is not executed.

`rows.lean.in` proves address bounds (including parameter indices), uniqueness, and that a reversed zero-padded sum matches a logical forward sum. This supplies the first pass. `layer.lean.in` proves `centerEq`: the centered tile agrees on valid lanes and is zero on padding. Simply subtracting the mean from the zero-filled input would leave **negative mean** there. `varianceEq` applies padding again to the squared centered tile. Finally `correct` proves each logical output has exactly one active writer with value `(x - mean) / root(variance + eps) * weight + bias`. This is a proof of the lowered model, not a verification of PyTorch, the Triton compiler or the runtime.
