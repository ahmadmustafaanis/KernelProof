# Shared kernel IR and symbolic verification

A first step toward verifying implementations instead of recognizing entire operations. `check` and `generate` use a common intermediate representation for polynomial pointwise kernels, whether they start as Triton or CUDA C++. It is an **internal** representation, not an API for submitting proof terms. Other backends still use specialized lowerings.

## Try unrolling

```python
from examples.unrolled import CUDA, TRITON, REFERENCE
from kernelproof import check

for backend, source in [('triton', TRITON), ('cuda', CUDA)]:
    result = check(REFERENCE, source, backend=backend, block=128, items_per_lane=2)
    assert result.verified, result.message
    print(result.assumptions)
```

[These kernels](../examples/unrolled.py) compute the same difference of squares. One uses two stripes and issues the higher-address store first. The other interleaves adjacent elements. Run `python3 -m examples.unrolled` to see both proofs and a scripted repair. Changing the sign in the second stripe gives a counterexample at **N=129, index 128**. No singleton input exercises that store. `constant_inputs` means fill each named vector with the indicated value.

**Launch contract.** Let `B=block`, `K=items_per_lane` and `T=B*K`. The caller must launch `ceil(N/T)` programs of `B` lanes or CUDA blocks of `B` threads, with all other dimensions one. The default `K=1` retains the original length and grid contract. For `K=2,3,4` require `1 <= N <= 2^31 - T`; use the same `K` when calling `generate`. This parameter is rejected for non-pointwise backends. Changing `K` changes the grid, not the source function signature.

Use explicit independent stores, not source loops. In Triton, use `mask=i < N` on each load and store at offset `i`. In CUDA use a separate `if (i < n)` for each store and its reads. Each store can compute a different expression; each must equal the same scalar specification at its own index. Reordered stores, fresh locals, commuted arithmetic, common base offsets and shared address computations are allowed. Loads may not depend on another slot or read the output. Ordinary [Triton](triton.md) and [CUDA](cuda.md) value and buffer restrictions still apply.

## What is shared

1. The [PyTorch parser](../kernelproof/frontend.py) builds the specification as a tree of scalar operations over numbered inputs. The Triton and [Clang](../kernelproof/cuda.py) lowerings construct a [Program](../kernelproof/ir.py) of ordered `Read` and `Write` effects. Each has a buffer, affine address and guard. An arithmetic expression uses a load's effect ID, **not** an assumed input value.
2. The executor checks every access, including unused reads. It requires the guard to select exactly its own address below the length, and resolves load IDs only when a prior read refers to the same address as the active write. A read from a different lane or from an inactive branch is not substituted as a valid input. The result is a backend-independent summary with one scalar expression per store.
3. Index addition and multiplication by nonnegative constants normalize to coefficients of `program*B`, `lane`, `B`, `1` and `program`. The trusted executor checks every intermediate at the largest allowed program and lane; nonnegative coefficients make that an upper bound. Variable products, subtraction, data-dependent offsets and potentially overflowing intermediates fail closed.
4. The executor looks for disjoint stores with a common lane stride `S` dividing `K`. Sort the stores by offset and number them `j=0..K-1`. Within a program the target formula is `(j // S) * B*S + lane*S + j % S`. `S=1` gives stripes, `S=K` interleaves, and `K=4, S=2` mixes the two. Layouts outside this family are not claimed incorrect.
5. [Lean](../kernelproof/unrolled.lean.in) receives the computed addresses and store expressions as individual clauses. It proves equality to the layout formula, constructs the inverse program/lane/slot for each valid output, proves bounds and uniqueness, and verifies each expression over a commutative ring. Exact probes look for disagreements in each slot; only successful proof checking gives `proved`.

The [trust boundary](verification.md) has not disappeared. The parsers, affine normalization, effect checks and mapping to the Lean model remain trusted. No GPU compilation, execution, performance or floating-point claim is implied. See [IR tests](../tests/test_ir.py) and [layout and proof mutation tests](../tests/test_unrolled.py).

## Row reduction schedules

The same `Row` IR represents the logical reduction and its normalized output on both backends. `Schedule` distinguishes a PyTorch specification, a reversed Triton tile, a CUDA halving tree and a CUDA single-owner fold over either the logical width or the padded block. This specialized grammar covers the original reductions and RMSNorm. For open compositions of arithmetic, row folds and broadcasts see the [expression graph backend](composition.md).

[CUDA lowering](../kernelproof/cuda_rows.py) records scratch effects. The executor starts with a pending `Fill`, which a block-wide `Barrier` makes visible. A `Halve` summarizes a loop with a checked barrier at each stage. A `Fold` instead records owner, initial accumulator, counter bounds, increment, scratch read and publication slot. Its result stays pending until another unconditional `Barrier`. `Consume(0)` must see a complete reduction. Missing synchronization, incorrect partners, nonzero starts, skipped slots or a wrong owner fail before proof emission.

The inferred schedule selects a proof of the fold before the shared row theorem connects it to the output. [Serial induction](../kernelproof/cuda_serial.lean.in) relates the accumulator after each prefix to the logical sum. The proof checks the read span is in bounds and the publishing thread is unique. [Tree induction](../kernelproof/cuda_tree.lean.in) instead proves disjoint per-stage accesses and the halving identity. The abstract barriers, block-local allocation and recognized operations remain trusted.

```sh
python3 -m examples.certificates cuda_proofs --backend cuda  # new directory
lean cuda_proofs/rms.lean
lean cuda_proofs/rms_serial.lean
```
