# What a KernelProof verdict means

`check` compares **mathematical translations of source programs**. A proof covers every input satisfying the stated contract, not just the tensors used in a test. It does not establish that a compiled GPU program behaves identically in floating point. `generate` uses the same checker; a model cannot mark its own proposal correct.

## Read the result

See [the eight-level report](report.md) for the difference between structural checks, Lean proofs, modeled floating-point probes and recorded outputs.

| `result.status` | Evidence | What to do |
|---|---|---|
| `proved` | Lean checked the modeled safety, coverage and value claims. `result.proof` contains the standalone certificate. | Check `result.assumptions`, the selected `result.block` and any width specialization against your launch. |
| `disproved` | A Python calculation found an exact input witness on which the translations differ. This is not a Lean proof of inequivalence. | Inspect `result.witness` and correct the arithmetic. |
| `unsupported` | A front end could not establish the required source form, memory pattern or operation. Even a correct program can be rejected. | Read `result.message` and compare your source to the backend guide. |
| `inconclusive` | No accepted proof, for example because a required tool was missing, a tactic failed, the process timed out or the axiom report was unexpected. | Check the diagnostic and toolchain. Do not treat it as proof or a counterexample. |

Only `.verified` indicates success. `Result` deliberately has no Boolean truth value. A new launch contract requires a new check.

### Counterexamples

Pointwise, rotation, gate and single-tile row backends try bounded exact probes. Passing them **never** establishes equivalence. In a row witness, `constant_inputs` means every element of the named input has that value. For positive constant rows (`x=2`, `w=3` when present), the checker can compare squared outputs as rational numbers without approximating a square root. Distinct squares imply distinct outputs.

Other backends reject unrecognized variants without constructing a witness. For example, the [FlashAttention tail-mask comparison](../evidence/README.md#one-character-flashattention-negative-control) shows an actual numerical failure for a source change the front end labels `unsupported`. The GPU comparison, not the static rejection, demonstrates that failure.

## What Lean checks

The [IR guide](ir.md) walks through symbolic execution of pointwise programs and CUDA scratch effects. The [checker](../kernelproof/checker.py) selects a restricted source language and instantiates its proof templates with validated data. It does not splice supplied identifiers, source code, tactics or model-written proofs into Lean.

- **Pointwise:** in the [certificate template](../kernelproof/proof.lean.in), `xs j i` is input `j` at element `i`. `safety` bounds signed offsets even for inactive lanes and proves active accesses are in range. `coverage` constructs the unique writer by quotient and remainder. `agreement` proves a polynomial identity over a commutative ring. `correct` connects the writer to the reference value.
- **Triton rows:** the [row model](../kernelproof/rows.lean.in) defines recursive sums of logical elements and reverse-order full tiles. Induction shows reversal and zero padding preserve the sum. The model checks address bounds and injectivity. `count n` embeds width as repeated field addition. The [scalar](../kernelproof/reduce.lean.in) and [RMSNorm](../kernelproof/rms.lean.in) theorems connect the reductions to the output stores. A shared `root` represents square root, with reciprocal square root lowered to `1 / root`. Equality holds for any common `root`; no RMSNorm identity is assumed. This does not verify a device square-root implementation.
- **CUDA rows:** the [halving-tree proof](../kernelproof/cuda_tree.lean.in) models shared-memory stages, proves per-stage bounds and nonconflicting access by distinct active threads, then proves the sum by induction on tree depth. The [single-owner proof](../kernelproof/cuda_serial.lean.in) instead proves a bounded serial fold and unique publication by thread zero. Both assume checked barriers publish complete block-local snapshots. See [CUDA assumptions](cuda.md).
- **Streaming operations:** [online softmax](softmax.md) and [attention](flash.md) prove rescaling invariants using a positive exponential satisfying `E(a-b) * E(b) = E(a)`. The distributed theorem assumes exact, synchronous collectives over equal nonempty KV shards and replicated queries. It proves the merge arithmetic, not communication or multi-GPU execution.

## Trust boundary and limitations

1. **Source translation is trusted.** The [Python front ends](../kernelproof/) use Python ASTs for PyTorch and Triton, and Clang CUDA ASTs for CUDA C++. Routing by operator name is only a hint. Each recognizer validates the full admitted program, including unused accesses, and tracks indexing, guards, shapes, state and effects as needed. This mapping to idealized semantics is not itself formally verified. The verifier never imports or runs submitted programs.
2. **The caller supplies the execution contract.** Shapes, contiguous layout, valid allocations, disjointness, positional arguments, stable inputs and launch geometry matter. Check the operation-specific assumptions. A proof about active writers is not a general GPU execution or race-freedom proof.
3. **Arithmetic is exact.** Even `(x+y)*(x-y)` and `x*x-y*y` may round differently. The proofs do not cover IEEE rounding, NaNs, overflow of data values, dtype conversions, autograd, compiler optimizations, performance or whether a particular device can compile and launch the kernel. The [GPU evidence](../evidence/README.md) and [CUDA smoke tests](../evidence/cuda_gpu.txt) cover particular executions only.
4. **Local tools must be trusted.** This includes Python, the relevant parser, templates, subprocess environment, Lean installation and Lean kernel. Input caps and timeouts are defensive limits, not an OS sandbox. Isolate hostile multi-tenant workloads separately.

## Proof replay

Lean runs in a fresh directory with a 20-second timeout and warnings treated as errors. The checker requires axiom reports for `safety` and `correct` limited to `propext`, `Classical.choice` and `Quot.sound`. No missing report or unchecked proof counts as success.

[Export and replay the certificates](usage.md#replay-a-proof) to inspect the actual theorem statements and assumptions. Independent replay checks the mathematics encoded in that file. It does **not** verify the source translator or the compiler.

## Design references

- [LARK](https://arxiv.org/abs/2611.02028) separates functional and memory behavior under exact arithmetic. KernelProof is narrower and trusts its front ends.
- [VeriTile](https://github.com/VeriInfra-Lab/VeriTile) distinguishes mathematical and machine semantics. KernelProof uses its own Lean models, not VeriTile's DSL.
- [Logos Research](https://www.logosresearch.ai/blog/verified-gpu-kernels/) describes deterministic translation and concrete counterexamples. Unlike that case study, KernelProof does not formally verify Float32 behavior.
- [Anthropic, Building effective agents](https://www.anthropic.com/research/building-effective-agents) motivates the evaluator–optimizer loop. Here a deterministic verifier replaces a model judge. [OpenAI, Check an agent's work with outcomes](https://developers.openai.com/api/docs/guides/agents-api/sessions/outcomes) and [Claude Agent SDK loop](https://platform.claude.com/docs/en/agent-sdk/agent-loop) inform the per-attempt feedback, bounded revisions and explicit stop reasons. No agent SDK or shell tool is required for model proposals.
