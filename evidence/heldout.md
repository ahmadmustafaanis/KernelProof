# Can KernelProof prove an operation it has never seen?

**Three of four new implementations proved on the first attempt. All four one-character arithmetic mutations were disproved by exact counterexamples.** The old checker returned `unsupported` for all eight. One positive example remains inconclusive, not a pass.

## Protocol

We froze the [primitive language and rubric](https://github.com/ahmadmustafaanis/KernelProof/blob/38586b0d1c3faf61412cfc8b10d8efc50487971b/docs/composition.md#independent-acceptance-protocol) and the verifier at `38586b0d1c3faf61412cfc8b10d8efc50487971b` before requesting any examples. The Git tree for `kernelproof/` was `ab6c8cf8af5aa74d8e5b36ccbe0664418240e321`. The [baseline](https://github.com/ahmadmustafaanis/KernelProof/commit/5e13aa1f4c62d737f5a7d8fe0fbc2b46996cd813) predates the graph engine.

Two fresh, isolated model sessions, one per backend, received the grammar and the same assignment: invent a scalar formula with a different number of reductions in the implementation, a matrix formula with dependent reductions and broadcasting, and a wrong arithmetic mutation for each. They had no file or execution tools and no access to this conversation, the implementation, tests, examples or each other's submissions. All submissions were fixed before any verdict; there was no repair round. We extracted the functions as text, applied each author's one literal substitution and [hashed all 12 files](../examples/heldout/SHA256SUMS). We ran the CLI from separate Git archives of both revisions, not the development checkout. No submitted program was executed.

These are four model-authored problems within a declared grammar, not a random sample of production kernels. Both scalar authors chose related energy formulas. The result demonstrates generalization to new compositions, not a production success rate or arbitrary program equivalence.

## First results

Lean 4.37.1, Apple Clang 21, `--block 64 --dtype off`, no width specialization. A proof covers every positive `M` and `1 ≤ N ≤ 64` with `M*N + 64 ≤ 2^31` under the documented exact arithmetic, disjoint contiguous layout and launch contracts. Both scalar implementations replace four reference sums with three differently arranged sums.

| Submitted pair | Baseline | Frozen verifier | Mutant | Exact witness: expected → actual |
|---|---|---|---|---|
| [Triton contrast score](../examples/heldout/triton_scalar.ref.txt) | unsupported | proved, replayed | disproved | N=1: 72 → 96 |
| [Triton threshold and weighted spill](../examples/heldout/triton_matrix.ref.txt) | unsupported | inconclusive | disproved | N=1: 6 → 4 |
| [CUDA paired energy](../examples/heldout/cuda_scalar.ref.txt) | unsupported | proved, replayed | disproved | N=1: −11 → −3 |
| [CUDA gap shift with mean absolute deviation](../examples/heldout/cuda_matrix.ref.txt) | unsupported | proved, replayed | disproved | N=2: 58 → 74 |

[Recorded verdicts, witnesses and certificate hashes](heldout.json) · [All submitted sources](../examples/heldout/)

The CUDA matrix case computes a row mean, feeds it to a second scan for absolute deviations, then broadcasts the result into a third loop with an algebraically rearranged output. It uses a single owner thread per row, not a performance-optimized parallel scan. Each accepted certificate was replayed with `lean`; `safety` and `correct` used only `propext`, `Classical.choice` and `Quot.sound`. The final theorem connects the stored expression to the specification and includes unique ownership.

The Triton matrix case exhausted Lean's recursion limit on the final agreement proof. Raising `maxRecDepth` through 65536 and using a larger thread stack did not recover the proof. No certificate was accepted. Rejecting its arithmetic mutation does not prove the original correct.

## Reproduce

From a checkout containing the fixtures, with Lean and Clang available:

```sh
python3 -m unittest tests.test_heldout -v
```

The regression permits the recorded recursion failure for that one case or a future proof, but does not count the failure as verified. To compare immutable revisions, use a fresh temporary directory and only the published text fixtures:

```sh
root="$PWD/examples/heldout"
work=$(mktemp -d)
for rev in 5e13aa1 38586b0; do
  mkdir "$work/$rev"
  git archive "$rev" kernelproof lean-toolchain | tar -xf - -C "$work/$rev"
  (
    cd "$work/$rev" || exit 1
    for backend in triton cuda; do
      for kind in scalar matrix; do
        name=${backend}_${kind}
        for variant in kernel mutant; do
          file=${name}_${variant}.lean
          python3 -m kernelproof check "$root/$name.ref.txt" "$root/$name.$variant.txt" \
            --backend "$backend" --block 64 --dtype off --proof "$file" && lean "$file"
        done
      done
    done
  )
done
```

Nonzero CLI exits are expected for disproved, unsupported and inconclusive cases. Read `status` in each JSON result rather than counting shell command successes.
