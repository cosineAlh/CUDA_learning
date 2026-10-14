 __global__ void reduce(const float* input, float* output, int N) {
     int idx = blockDim.x * blockIdx.x + threadIdx.x;
     if (idx < N) atomicAdd(output, input[idx]);
 }

//__shfl_sync()：拷贝来自任意laneId(0~31)线程里的值
// __shf_xor_sync()：拷贝来自一个计算出来的laneId(0~31)线程里的值
// __shfl_up_sync()：拷贝来自有一定偏移量laneId更小的线程里的值
// __sync_down_sync()：拷贝来自有一定偏移量laneId更大的线程里的值

 __global__ void reduce_shuffle(const float* input, float* output, int N) {
    __shared__ float shared_data[32];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x / 32; // current thread is in which warp
    int lane_id = threadIdx.x % 32; // current thread's lane id in

    float val = 0.0f;
    #pragma unroll
    for (int offset = 32 >> 1; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    if (lane_id == 0) {
        shared_data[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane_id < (blockDim.x / 32)) ? shared_data[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = 32 >> 1; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane_id == 0) {
            atomicAdd(output, val);
        }
    }
 }

 __global__ void reduce_shuffle_float4(float* d_x, float* d_y, const int N) {
     __shared__ float s_y[32];
     int idx = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
     int warpId = threadIdx.x / warpSize;
     int laneId = threadIdx.x % warpSize;
     float val = 0.0f;
     if (idx < N) {
         float4 tmp_x = FLOAT4(d_x[idx]);
         val += tmp_x.x;
         val += tmp_x.y;
         val += tmp_x.z;
         val += tmp_x.w;
     }
     #pragma unroll
     for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
         val += __shfl_down_sync(0xFFFFFFFF, val, offset);
     }

     if (laneId == 0) s_y[warpId] = val;
     __syncthreads();

     if (warpId == 0) {
         int warpNum = blockDim.x / warpSize;
         val = (laneId < warpNum) ? s_y[laneId] : 0.0f;
         for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
             val += __shfl_down_sync(0xFFFFFFFF, val, offset);
         }
         if (laneId == 0) atomicAdd(d_y, val);
     }
 }