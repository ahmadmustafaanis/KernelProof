extern "C" __global__ void fused(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i];
    float b = y[i];
    out[i] = a*a - b*b;
}

extern "C" __global__ void row_sum(const float* x, float* out, int n) {
    __shared__ float buf[128];
    int t = threadIdx.x;
    int i = blockIdx.x*n + t;
    float a = t < n ? x[i] : 0.0f;
    buf[t] = a;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (t < s) buf[t] += buf[t+s];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = buf[0];
}

extern "C" __global__ void row_mean(const float* x, float* out, int n) {
    __shared__ float buf[128];
    int t = threadIdx.x;
    int i = blockIdx.x*n + t;
    float a = t < n ? x[i] : 0.0f;
    buf[t] = a;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (t < s) buf[t] += buf[t+s];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = buf[0] / n;
}

extern "C" __global__ void row_squares(const float* x, float* out, int n) {
    __shared__ float buf[128];
    int t = threadIdx.x;
    int i = blockIdx.x*n + t;
    float a = t < n ? x[i] : 0.0f;
    buf[t] = a*a;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (t < s) buf[t] += buf[t+s];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = buf[0];
}

extern "C" __global__ void rms(const float* x, const float* w, float* out, int n) {
    __shared__ float buf[128];
    int t = threadIdx.x;
    int i = blockIdx.x*n + t;
    float a = t < n ? x[i] : 0.0f;
    buf[t] = a*a;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (t < s) buf[t] += buf[t+s];
        __syncthreads();
    }
    if (t < n) out[i] = a * rsqrtf(buf[0] / n + 1e-5f) * w[t];
}

extern "C" __global__ void fused_wrong(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i];
    float b = y[i];
    out[i] = a*a + b*b;
}

// HOST
extern "C" int launch(int op, const float* x, const float* y, float* out,
                      int rows, int n, cudaStream_t stream) {
    if (rows < 1 || n < 1 || n > 128) return cudaErrorInvalidValue;
    int count = rows * n;
    int blocks = (count + 127) / 128;
    switch (op) {
        case 0: fused<<<blocks, 128, 0, stream>>>(x, y, out, count); break;
        case 1: row_sum<<<rows, 128, 0, stream>>>(x, out, n); break;
        case 2: row_mean<<<rows, 128, 0, stream>>>(x, out, n); break;
        case 3: row_squares<<<rows, 128, 0, stream>>>(x, out, n); break;
        case 4: rms<<<rows, 128, 0, stream>>>(x, y, out, n); break;
        case 5: fused_wrong<<<blocks, 128, 0, stream>>>(x, y, out, count); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
