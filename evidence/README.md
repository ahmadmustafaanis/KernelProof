# KernelProof proof and execution evidence

**Different questions:** Does Lean prove the two translations equal for *every* admissible input under the exact model? Did the reviewed Triton code match PyTorch numerically on the *particular* FP32 tensors tested? The second is not a substitute for the first. The GPU tests do not run anything received by `check` or `generate`.

Hardware/software: one NVIDIA RTX A6000, PyTorch 2.4.1+cu124, Triton 3.0.0. Both fixed runners exited successfully; all 23 `torch.testing.assert_close` comparisons passed (`atol=rtol=2e-5`). [Recorded output](gpu.txt) contains the fixture SHA-256 hashes and all comparison lines, omitting compiler warnings (a `_POSIX_C_SOURCE` redefinition). Sources copied to the isolated run directory were hash-checked against the local examples. Maximum absolute errors below are rounded, across the listed cases for each operation. No timing or speedup claims.

| Operation | Lean `check` | FP32 examples, worst absolute error | Scope and limitations |
|---|---|---|---|
| Fused elementwise | proved | 5, 185, 640 elements; 4.77e-7 | difference of squares, 1-D masked tiles |
| Row sum | proved | 5 × {1,37,128}; 1.91e-6 | one tile per row |
| Row mean | proved | same; 1.49e-8 | logical width, not padded width |
| Sum of squares | proved | same; 3.81e-6 | zero padding before squaring |
| Weighted RMSNorm | proved | same plus unmasked 5 × 128; 4.77e-7 | exact reciprocal square root, epsilon 1e-5; zero and tiny rows included |
| RoPE | proved | 7 × 38; 2.38e-7 | interleaved pairs, strided reads, two stores |
| SwiGLU | proved | 7 × 38; 2.38e-7 | exact SiLU and sigmoid formulas, shared exp |
| LayerNorm | proved | 7 × 38; 1.04e-5 | centered second reduction, masked `where`, affine bias |
| Tiled matrix multiplication | proved | (37 × 45) @ (45 × 51); 0 | 2-D grid, BM=block, BN=BK=32, exact dot and masked K tails |
| Online softmax | proved | 7 × 83; 7.45e-9 | exact positive exponential with shift law, late maximum 1000 |
| FlashAttention-style streaming attention | proved | Q 35 × 32, K/V 74 × 32; 9.54e-7 | one noncausal head; streaming rescaling, two matrix products per tile |
| Distributed attention | proved (abstract collectives) | same head, 2 × 37 KV rows; 9.54e-7 | **two shards simulated on one GPU**; partial Triton kernels, PyTorch max/rescale/sum merge vs unsharded SDPA. Actual collectives, interconnect, process groups and multiple GPUs **not tested**. |

`examples/advanced.py` passes the reference and candidate source to `check`; all seven current fixture pairs pass under their respective contracts. Each proof applies to a restricted family, not all implementations of the named operation. The distributed coverage fixture includes the multi-function collective implementation, not just its local kernel. For this row the numerical runner exercises the merge algorithm but not the collective wrappers.

## One-character FlashAttention negative control

Run `python examples/flash_tail_bug.py` on CUDA. This separate, fixed test changes the score mask from `j < N` to `j <= N`, leaving the actual key and value load masks unchanged. The original gets `proved`; the mutated kernel gets `unsupported` at the source recognizer, not a Lean disproof. The GPU comparison supplies the counterexample. With Q and K zero and V one, the extra lane contributes one to the denominator and zero to the numerator.

RTX A6000, PyTorch 2.4.1+cu124, Triton 3.0.0, FP32, one query, head dimension and tile size 32:

| Keys | PyTorch | Correct Triton | Buggy Triton | Buggy vs reference |
|---|---:|---:|---:|---|
| 32 | 1.00000000 | 1.00000000 | 1.00000000 | passes |
| 33 | 1.00000000 | 0.99999994 | 0.97058827 | fails, as expected (33/34) |

## Reproduce

From the project directory, without a GPU:

```sh
python3 -m examples.rows
python3 -m examples.advanced
python3 -m unittest discover -s tests -v
lean examples/RowMean.lean
lean examples/RMSNorm.lean
```

Tests include output counterexamples for wrong reduction expression, division by padded rather than logical width, changed epsilon and missing weight. Wrong axes, missing masks, nonzero fill, transposed/bad weight addresses and bad stores are rejected as unsupported. These negative controls are analyzed as source only, never executed on hardware. Generator regressions exercise both mean and RMSNorm repair after a bad denominator. Advanced controls include reversed rotary signs, swapped gate inputs, unmasked centering, wrong matrix strides, stale softmax state, incorrect attention rescaling and missing collective reductions. A separate pointwise regression passes every probe but fails Lean.

Optional numerical reproduction on a trusted CUDA system with PyTorch and Triton installed, after reviewing the fixed scripts:

```sh
python examples/rows_gpu.py
python examples/advanced_gpu.py
```

Seeds 8 and 42 respectively. Only the two hand-written scripts are needed. This is an opt-in correctness smoke test, not a compiler proof, general stress test or automated runner for generated code.
