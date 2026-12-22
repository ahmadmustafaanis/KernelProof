"""A second CUDA schedule for the same row formulas. Static analysis only."""
from kernelproof import check
from .cuda import CASES

RMS = '''__global__ void norm(const float *x, const float *w, float *out, int n) {
    __shared__ float scratch[128];
    int t = threadIdx.x;
    int i = blockIdx.x * n + t;
    float a = t < n ? x[i] : 0.0f;
    scratch[t] = a * a;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            sum += scratch[j];
        }
        scratch[0] = sum;
    }
    __syncthreads();
    if (t < n) out[i] = a * rsqrtf(scratch[0] / n + 1e-5f) * w[t];
}'''

if __name__ == '__main__':
    ref, tree = CASES['rms']
    for kind, kernel in [('tree', tree), ('serial', RMS), ('missing barrier', RMS.replace('__syncthreads();', '', 1))]:
        r = check(ref, kernel, backend='cuda')
        print(kind, r.status, r.message)
