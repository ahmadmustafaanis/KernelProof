# Tiled matrix multiplication

`examples.advanced.CASES['Tiled matmul']` contains the two source strings from `examples/advanced_gpu.py`. Use `block=32` for the example's tile sizes. The proof is not specialized to its matrix sizes.

## Contract

* The reference returns `torch.matmul(a, b)`, `torch.mm(a, b)` or `a @ b` in parameter order. Both matrices have rank two; there is no batching or transpose.
* The kernel takes contiguous row-major float32 buffers `A[M,K]`, `B[K,N]` and fresh `Out[M,N]`, all disjoint, then positive integers `M,N,K`, then three constexpr tile sizes `BM=block`, `BN=BK=32`. The grid is `(ceil(M/BM), ceil(N/BN))`. Parameter names are immaterial; positions determine roles.
* Each of `(M+BM)*(K+BK)`, `(K+BK)*(N+BN)` and `(M+BM)*(N+BN)` must be at most `2^31`. These conservative bounds cover element offsets computed even on masked lanes.
* The mathematical model uses exact field operations. In particular `tl.dot` means a sum of products over a full inner tile; neither `input_precision="ieee"` nor the float32 buffers imply an IEEE rounding proof. There is no claim about floating-point error, NaNs, hardware resource limits, grid feasibility, generated machine code or whether a particular Triton backend compiles a proposal.

## What is checked

`kernelproof/matmul.py` is a trusted static lowering, not an interpreter. It assumes the ordinary meanings of `torch`, `triton`, `tl` and `range`. It checks the signature and entire body, tracking expression roles through fresh local bindings: program axes, tile lanes, singleton broadcast dimensions, strides, pointer bases, strict mask conjunctions, zero padding and dot operands. It requires one zero accumulator, one `range(0,K,BK)` loop with one addition to that accumulator per iteration, then a single masked store. For example, a separate offset temporary, reversed mask conjuncts, and a dot temporary followed by `acc = acc + part` are supported. Other code is rejected, not declared incorrect. The front end never runs the submitted functions. Every admitted pair lowers to the same parametric semantics; only the validated integer `block` is inserted into Lean.

In `kernelproof/matmul.lean.in`, `safety` bounds the row-major offsets for all three buffers and shows each enabled memory operation is in bounds. `flatten` joins full `BK` reductions into one sum. `value` uses the actual input masks to turn excess inner lanes into zeros and `unpad` removes them, leaving the length-`K` reference dot product. `correct` constructs the owning grid and lane coordinates of each valid output, proves the stored value equals that reference, and proves no other writer can target the same flat offset. The proofs use Lean's standard library, with no assumed matrix identity.

Run `python3 -m unittest discover -s tests -p test_matmul.py -v` to check the fixture, a variant and rejection cases without GPU dependencies.
