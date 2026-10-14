__device__ float atomicMax(float *address, float val) {
    int *address_as_int = (int *)address;
    int old = *address_as_int, assumed;

    do {
        assumed = old;
        old = atomicCAS(address_as_int, assumed, __float_as_int(fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);

    return __int_as_float(old);
}

__global__ void max_kernel(float *input, float *output, int N) {
    __shared__ float smem[32];
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int warpId = threadIdx.x / 32;
    int laneId = threadIdx.x % 32;

    float val = (idx < N) ? input[idx] : -FLT_MAX;
    for (int offset = 32 >> 1; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    if (laneId == 0) {
        smem[warpId] = val;
    }
    __syncthreads();

    if (warpId == 0) {
        int warpNum = blockDim.x / 32;
        val = (laneId < warpNum) ? smem[laneId] : -FLT_MAX;
        for (int offset = 32 >> 1; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
        }
        if (laneId == 0) {
            atomicMax(output, val);
        }
    }
}

__global__ void sum_kernel(float *input, float *output, int N) {
    __shared__ float smem[32];
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int warpId = threadIdx.x / 32;
    int laneId = threadIdx.x % 32;

    float val = (idx < N) ? input[idx] : 0.0f;
    for (int offset = 32 >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    if (laneId == 0) {
        smem[warpId] = val;
    }
    __syncthreads();

    if (warpId == 0) {
        int warpNum = blockDim.x / 32;
        val = (laneId < warpNum) ? smem[laneId] : 0.0f;
        for (int offset = 32 >> 1; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (laneId == 0) {
            atomicAdd(output, val);
        }
    }
}

__global__ void softmax_kernel(float *input, float *output, int N, float max_val, float sum_val) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < N) {
        float exp_val = expf(input[idx] - max_val);
        output[idx] = exp_val / sum_val;
    }
}