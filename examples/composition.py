"""One sum in the specification, three moments in both implementations."""
from kernelproof import check

REFERENCE = '''def distance(a, b):
    return ((a - b) ** 2).sum(dim=-1)
'''

TRITON = '''@triton.jit
def transform(A, B, Out, N, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    i = r*N + j
    x = tl.load(A + i, j < N, 0.)
    y = tl.load(B + i, j < N, 0.)
    cross = tl.sum(x*y, 0)
    tl.store(Out + r, tl.sum(x*x, 0) + tl.sum(y*y, 0) - 2*cross)
'''

CUDA = '''__global__ void scan(const float* a, const float* b, float* out, int n) {
    if (threadIdx.x != 0) return;
    int row = blockIdx.x;
    float xx=0.0f, xy=0.0f, yy=0.0f;
    for (int j=0; j<n; ++j) {
        int i = row*n + j;
        float u = a[i], v = b[i];
        xx += u*u;
        xy += u*v;
        yy += v*v;
    }
    out[row] = yy - 2*xy + xx;
}'''

if __name__ == '__main__':
    for backend, source in [('triton', TRITON), ('cuda', CUDA)]:
        for candidate in (source, source.replace('- 2*', '+ 2*')):
            result = check(REFERENCE, candidate, backend=backend)
            print(backend, result.status, result.witness or result.message)
