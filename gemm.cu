__global__ void gemm(float* A, float *B, float* C, int M, int N, int K) {
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float acc = 0.0f;
    for (int i = 0; i < K; ++i) {
        acc += A[idy * K + i] * B[i * N + idx];
    }

    C[idy * N + idx] = acc;
}

__global__ void gemm_coalesced(float* A, float *B, float* C, int M, int N, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid / N;
    int col = tid % N;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int i = 0; i < K; ++i) {
            acc += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = acc;
    }
}

template<int TILE>
__global__ void gemm_smem(float *A, float *B, float *C, int M, int N, int K) {
    __shared__ float smem_A[TILE][TILE];
    __shared__ float smem_B[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    float acc = 0.0f;
    for (int i = 0; i < K; i += TILE) {
        if (row < M && (i + tx) < K) {
            smem_A[ty][tx] = A[row * K + (i + tx)];
        } else {
            smem_A[ty][tx] = 0.0f;
        }

        if (col < N && (i + ty) < K) {
            smem_B[ty][tx] = B[(i + ty) * N + col];
        } else {
            smem_B[ty][tx] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += smem_A[ty][k] * smem_B[k][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

template<int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_float4(const float* A, const float* B, float* C, int M, int N, int K){
    __shared__ float As[BK][BM], Bs[BK][BN];
    const int tid = threadIdx.x;
    const int tx = tid % (BN / TN), ty = tid / (BN / TN);
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    A += (size_t)cRow * K;  B += cCol;  C += (size_t)cRow * N + cCol;

    // 每个线程搬 A 的一个 float4（BM*BK/4 = 256 个 float4，正好 256 线程）
    const int aRow = tid / (BK / 4), aCol = (tid % (BK / 4)) * 4;
    const int bRow = tid / (BN / 4), bCol = (tid % (BN / 4)) * 4;
    const int bStride = blockDim.x / (BN / 4);
    float acc[TM][TN] = {0.f};
    float fa[TM], fb[TN];

    for (int k0 = 0; k0 < K; k0 += BK){
        float4 a = *reinterpret_cast<const float4*>(&A[(size_t)aRow * K + aCol]);
        As[aCol + 0][aRow] = a.x;  As[aCol + 1][aRow] = a.y;
        As[aCol + 2][aRow] = a.z;  As[aCol + 3][aRow] = a.w;   // 转置写入
        #pragma unroll
        for (int r = 0; r < BK; r += bStride)
            *reinterpret_cast<float4*>(&Bs[bRow + r][bCol]) =
                *reinterpret_cast<const float4*>(&B[(size_t)(bRow + r) * N + bCol]);
        __syncthreads();
        A += BK;  B += (size_t)BK * N;
        #pragma unroll
        for (int k = 0; k < BK; k++){
            #pragma unroll
            for (int i = 0; i < TM; i += 4)
                *reinterpret_cast<float4*>(&fa[i]) = *reinterpret_cast<float4*>(&As[k][ty * TM + i]);
            #pragma unroll
            for (int j = 0; j < TN; j += 4)
                *reinterpret_cast<float4*>(&fb[j]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN + j]);
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] += fa[i] * fb[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j += 4)
            *reinterpret_cast<float4*>(&C[(size_t)(ty * TM + i) * N + tx * TN + j]) =
                *reinterpret_cast<float4*>(&acc[i][j]);
}

template<int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_doublebuffer(const float* A, const float* B, float* C, int M, int N, int K){
    __shared__ float As[2][BK][BM], Bs[2][BK][BN];   // ← 两块，乒乓
    const int tid = threadIdx.x;
    const int tx = tid % (BN / TN), ty = tid / (BN / TN);
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    A += (size_t)cRow * K;  B += cCol;  C += (size_t)cRow * N + cCol;
    const int aRow = tid / (BK / 4), aCol = (tid % (BK / 4)) * 4;
    const int bRow = tid / (BN / 4), bCol = (tid % (BN / 4)) * 4;
    const int bStride = blockDim.x / (BN / 4);
    float acc[TM][TN] = {0.f};
    float fa[TM], fb[TN];

    // 预取第 0 块
    {
        float4 a = *reinterpret_cast<const float4*>(&A[(size_t)aRow * K + aCol]);
        As[0][aCol+0][aRow]=a.x; As[0][aCol+1][aRow]=a.y; As[0][aCol+2][aRow]=a.z; As[0][aCol+3][aRow]=a.w;
        #pragma unroll
        for (int r = 0; r < BK; r += bStride)
            *reinterpret_cast<float4*>(&Bs[0][bRow+r][bCol]) =
                *reinterpret_cast<const float4*>(&B[(size_t)(bRow+r)*N + bCol]);
    }
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK){
        float4 na; float4 nb[BK / 8 > 0 ? BK / 8 : 1];
        const bool hasNext = (k0 + BK) < K;
        if (hasNext){                                 // 先把下一块的 global load 发出去
            const float* An = A + BK;
            const float* Bn = B + (size_t)BK * N;
            na = *reinterpret_cast<const float4*>(&An[(size_t)aRow * K + aCol]);
            int c = 0;
            #pragma unroll
            for (int r = 0; r < BK; r += bStride)
                nb[c++] = *reinterpret_cast<const float4*>(&Bn[(size_t)(bRow+r)*N + bCol]);
        }
        #pragma unroll
        for (int k = 0; k < BK; k++){                 // 用当前块做计算（延迟被 ① 掩盖）
            #pragma unroll
            for (int i = 0; i < TM; i += 4)
                *reinterpret_cast<float4*>(&fa[i]) = *reinterpret_cast<float4*>(&As[cur][k][ty*TM+i]);
            #pragma unroll
            for (int j = 0; j < TN; j += 4)
                *reinterpret_cast<float4*>(&fb[j]) = *reinterpret_cast<float4*>(&Bs[cur][k][tx*TN+j]);
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] += fa[i] * fb[j];
        }
        if (hasNext){                                 // 写进另一块 buffer
            int nxt = cur ^ 1;
            As[nxt][aCol+0][aRow]=na.x; As[nxt][aCol+1][aRow]=na.y;
            As[nxt][aCol+2][aRow]=na.z; As[nxt][aCol+3][aRow]=na.w;
            int c = 0;
            #pragma unroll
            for (int r = 0; r < BK; r += bStride)
                *reinterpret_cast<float4*>(&Bs[nxt][bRow+r][bCol]) = nb[c++];
            A += BK;  B += (size_t)BK * N;
            __syncthreads();                // 每轮只要一次 sync
            cur = nxt;
        }
    }
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j += 4)
            *reinterpret_cast<float4*>(&C[(size_t)(ty*TM+i)*N + tx*TN + j]) =
                *reinterpret_cast<float4*>(&acc[i][j]);
}