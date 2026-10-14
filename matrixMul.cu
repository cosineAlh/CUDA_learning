# include <stdio.h>

# define M 4
# define K 4
# define N 4
# define BLOCK_SIZE 32

__global__ void matrixMul(int *A, int *B, int *C, int m, int n, int k) {
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;

    int sum = 0;
    if (nx < m && ny < n) {
        for (int i = 0; i < k; i++) {
            sum += A[nx * k + i] * B[i * n + ny];
        }
        C[nx * n + ny] = sum;
    }
}

__global__ void matrixMulShared(int *A, int *B, int *C, int m, int n, int k) {
    __shared__ int As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ int Bs[BLOCK_SIZE][BLOCK_SIZE];

    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;

    int sum = 0;
    for (int i = 0; i < (k + BLOCK_SIZE - 1) / BLOCK_SIZE; i++) {
        if (nx < m && i * BLOCK_SIZE + threadIdx.y < k) {
            As[threadIdx.x][threadIdx.y] = A[nx * k + i * BLOCK_SIZE + threadIdx.y];
        } else {
            As[threadIdx.x][threadIdx.y] = 0;
        }
        if (ny < n && i * BLOCK_SIZE + threadIdx.x < k) {
            Bs[threadIdx.x][threadIdx.y] = B[(i * BLOCK_SIZE + threadIdx.x) * n + ny];
        } else {
            Bs[threadIdx.x][threadIdx.y] = 0;
        }
        __syncthreads();

        for (int j = 0; j < BLOCK_SIZE; j++) {
            sum += As[threadIdx.x][j] * Bs[j][threadIdx.y];
        }
        __syncthreads();
    }

    if (nx < m && ny < n) {
        C[nx * n + ny] = sum;
    }
}

int main() {
    // host mem
    int *h_A, *h_B, *h_C;
    h_A = (int *)malloc(sizeof(int) * M * K);
    h_B = (int *)malloc(sizeof(int) * K * N);
    h_C = (int *)malloc(sizeof(int) * M * N);

    // initialize matrices A and B
    for (int i = 0; i < M * K; i++) {
        h_A[i] = i + 1;
    }
    for (int i = 0; i < K * N; i++) {
        h_B[i] = i + 1;
    }

    // device mem
    int *d_A, *d_B, *d_C;
    cudaMalloc((void **)&d_A, sizeof(int) * M * K);
    cudaMalloc((void **)&d_B, sizeof(int) * K * N);
    cudaMalloc((void **)&d_C, sizeof(int) * M * N);

    // copy data from host to device
    cudaMemcpy(d_A, h_A, sizeof(int) * M * K, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeof(int) * K * N, cudaMemcpyHostToDevice);

    // kernel launch
    unsigned int grid_rows = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;
    unsigned int grid_cols = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dim3 dimGrid(grid_cols, grid_rows);
    dim3 dimBlock(BLOCK_SIZE, BLOCK_SIZE);
    matrixMul<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, M, N, K);

    // copy data from device to host
    cudaMemcpy(h_C, d_C, sizeof(int) * M * N, cudaMemcpyDeviceToHost);

    // print the result
    for (int i = 0; i < M * N; i++) {
        printf("%d ", h_C[i]);
    }
    printf("\n");

    // free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // free host memory
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}