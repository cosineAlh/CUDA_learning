const int TILE_DIM = 32;

__global__ void transpose(float *A, float *B, int width, int height) {
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;
    if (nx < width && ny < height) {
        // A is coalesced
        B[nx * height + ny] = A[ny * width + nx];
        // B is coalesced
        // B[ny * width + nx] = A[nx * height + ny];
        // ldg
        // B[nx * height + ny] = __ldg(&A[ny * width + nx]);
    }
}

__global__ void transposeShared(float *A, float *B, int width, int height) {
    // both A and B are coalesced
    __shared__ float smem[TILE_DIM][TILE_DIM];
    int nx_a = blockIdx.x * TILE_DIM + threadIdx.x;
    int ny_a = blockIdx.y * TILE_DIM + threadIdx.y;
    if (nx_a < width && ny_a < height) {
        smem[threadIdx.y][threadIdx.x] = A[ny_a * width + nx_a];
    }

    __syncthreads();

    int nx_b = blockIdx.x * TILE_DIM + threadIdx.y;
    int ny_b = blockIdx.y * TILE_DIM + threadIdx.x;
    if (nx_b < width && ny_b < height) {
        // bank conflict
        B[nx_b * width + ny_b] = smem[threadIdx.x][threadIdx.y];
    }
}

__global__ void transposeSharedNoBankConflict(float *A, float *B, int width, int height) {
    __shared__ float smem[TILE_DIM][TILE_DIM+1];
    int nx_a = blockIdx.x * TILE_DIM + threadIdx.x;
    int ny_a = blockIdx.y * TILE_DIM + threadIdx.y;
    if (nx_a < width && ny_a < height) {
        smem[threadIdx.y][threadIdx.x] = A[ny_a * width + nx_a];
    }

    __syncthreads();

    int nx_b = blockIdx.x * TILE_DIM + threadIdx.y;
    int ny_b = blockIdx.y * TILE_DIM + threadIdx.x;
    if (nx_b < width && ny_b < height) {
        // bank conflict
        B[nx_b * width + ny_b] = smem[threadIdx.x][threadIdx.y];
    }
}
