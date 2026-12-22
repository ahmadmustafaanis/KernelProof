"""Two implementations of the same two-output-per-lane map, no GPU needed."""
from kernelproof import check, generate

REFERENCE = 'def blend(x, y): return (x + y)*(x - y)'

# Contiguous vectors per store. The second store can be completely inactive.
TRITON = '''@triton.jit
def stripe(X, Y, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * (BLOCK * 2) + tl.arange(0, BLOCK)
    j = i + BLOCK
    a = tl.load(X + i, mask=i < N)
    b = tl.load(Y + i, mask=i < N)
    c = tl.load(X + j, mask=j < N)
    d = tl.load(Y + j, mask=j < N)
    tl.store(Out + j, c*c - d*d, mask=j < N)
    tl.store(Out + i, (a+b)*(a-b), mask=i < N)
'''

# Interleaved: each thread owns two adjacent elements, independently guarded.
CUDA = '''__global__ void pairs(const float* x, const float* y, float* out, int n) {
    int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    int j = i + 1;
    if (i < n) out[i] = x[i]*x[i] - y[i]*y[i];
    if (j < n) {
        float a = x[j]; float b = y[j];
        out[j] = (a-b)*(b+a);
    }
}'''

if __name__ == '__main__':
    for backend, src in [('triton', TRITON), ('cuda', CUDA)]:
        r = check(REFERENCE, src, backend=backend, items_per_lane=2)
        print(backend, r.status, r.message, r.assumptions)
    replies = iter([TRITON.replace('c*c - d*d', 'c*c + d*d'), TRITON])
    run = generate(REFERENCE, provider=lambda _: next(replies), items_per_lane=2)
    for step in run.trace:
        print(step.result.status, step.result.witness or step.result.message)
