# Read the eight-level report

`check()` asks eight separate questions. A proof of exact equivalence and a failed floating-point test can both be correct. `result.status`, `.verified`, the CLI exit code and `generate()`'s stopping rule still refer to the **exact** verdict, not a numerical acceptance policy.

```python
from examples.demo import REFERENCE, KERNEL
from kernelproof import check

r = check(REFERENCE, KERNEL, dtype='float32', atol=1e-6, rtol=1e-5)
print(r.summary())
print(r.levels['L6'].metrics)
print(r.levels['L7'].metrics.get('example'))
```

Run `python3 -m examples.hierarchy` for two end-to-end examples, including the [recorded CUDA epsilon mutation](../evidence/cuda_epsilon.txt). No source program runs. Each `Level` has `name`, `status`, `evidence`, `detail`, `metrics` and `as_dict()`.

| Level | Question | Evidence and limits |
|---|---|---|
| L1 Shape and layout | Do these operations and addresses fit the same tensor contract? | `checked` by the front end. Shapes, allocation, strides and launch geometry are assumptions, not runtime inspections. |
| L2 Memory safety | Are modeled active accesses in bounds? | Lean `safety`, under the stated bounds and memory assumptions. |
| L3 Parallel correctness | Is each output covered by a unique writer? | Lean ownership/coverage, including modeled scratch obligations where applicable. Not general race, synchronization or hardware correctness. |
| L4 Mathematical equivalence | Do all exact output values agree? | Full Lean proof or an exact calculated witness. `unsupported` and `inconclusive` imply neither equality nor inequality. |
| L5 Bitwise equivalence | Do ordinary sample outputs have identical encodings? | Bit comparisons in the selected format. Signed zeros differ; NaN payloads may be changed by conversion. |
| L6 Numerical accuracy | Are ordinary sample outputs close enough? | Tolerance failures, maximum absolute and relative errors, ULP distance, RMSE and nonfinite counts. |
| L7 Numerical stability | Does the comparison hold on stress inputs? | Separate stress sample suite. A tolerance failure or any nonfinite candidate output fails this check. Not a worst-case bound or condition-number analysis. |
| L8 Determinism | Did any repeated output change bits? | Requires actual repeat samples from the caller. Identical trials do not prove determinism for all inputs or schedules. |

The last four levels report `tested_pass`, `tested_fail` or `not_checked`, **never** `proved`. `unknown` means formal evidence could not be established. A rejected syntax or mask is not a proof that an access is unsafe. On a pointwise or row arithmetic counterexample, KernelProof attempts a separate Lean proof for L2–L3. If it succeeds, `result.layout_proof` contains `safety` and `coverage` only. `result.proof` and CLI `--proof` are reserved for full success.

## Automatic pointwise probes

For supported polynomial pointwise programs, `rounded_ir` compares 32 seeded ordinary input vectors per store and eight stress patterns per store, including signed zero, a subnormal, near-zero and nearly equal values, mixed scales and large neighbors. L5–L6 summarize the ordinary cases; L7 reports the stress cases separately. The example in a failing metric includes its label and the constant input values for that slot.

The CPU model rounds inputs, literals and each arithmetic operation to `float16`, `float32` (default) or `float64`. It preserves unary negation and source expression order. This format is a **what-if setting**, not inferred hardware precision. There is no fused multiply-add, promotion model, device-specific flushing of subnormals, compiler optimization or guarantee of equivalence to an actual PyTorch or GPU run. For other backends, including row reductions, no floating-point results are inferred from idealized formulas. Pass `dtype=None` for static-only checking.

## Supply recorded outputs for any backend

```python
from examples.demo import REFERENCE, KERNEL
from kernelproof import check, Observation

# Illustrative output records, not measured GPU data.
cases = [
    Observation([3.0], [3.0], repeats=[[3.0], [3.00000024]], label='same input'),
    Observation([0.0], [0.001], stress=True, label='near cancellation'),
]
r = check(REFERENCE, KERNEL, observations=cases)
print(r.levels['L8'].status)  # tested_fail
```

Each `Observation` has nonempty, equal-length flat `expected` and `actual` lists. `repeats` contains **additional candidate outputs on the same input**, not successive different test inputs. `stress=True` selects L7 instead of L5–L6. Include both ordinary and stress cases for both reports. L8 compares each rerun to its own initial candidate output. The checker cannot attest to the origin, launch configuration, input identity or completeness of these records. `caller_outputs` **replaces** automatic probes and never changes the exact verdict.

CLI equivalent: `python3 -m kernelproof check ref.py kernel.py --dtype float32 --atol 1e-6 --rtol 1e-5 --observations runs.json`. The optional file must be a JSON array of records, at most 4 MB. Use `--dtype off` without observations to disable probing.

```json
[{"expected":[3.0],"actual":[3.0],"repeats":[[3.0],[3.00000024]],"label":"same input"},
 {"expected":[0.0],"actual":[0.001],"stress":true,"label":"near cancellation"}]
```

## Metric conventions

Both sides are rounded to the selected dtype before comparison. For finite pairs, the test is `abs(actual - expected) <= atol + rtol * abs(expected)` with nonnegative finite tolerances (defaults `1e-6` and `1e-5`). Maximum relative error uses `abs(expected)` as denominator; at zero it is zero for equality, infinity otherwise. ULP distance counts representable steps with the two zeros at the same rank. RMSE and error maxima cover only finite pairs and are null when none exist. Like-signed infinities match for L6; NaNs always fail tolerance even when their bits match. Nonfinite metric values are strings in JSON. First-mismatch indices are zero-based in the concatenated batch, with the original case and element in `example` where available.
