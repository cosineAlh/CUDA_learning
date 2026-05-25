#pragma once

#include <stdexcept>
#include <utility>

namespace cuda_sim {

struct dim3 {
    int x;
    int y;
    int z;

    constexpr dim3(int x_value = 1, int y_value = 1, int z_value = 1)
        : x(x_value), y(y_value), z(z_value) {}
};

inline thread_local dim3 threadIdx;
inline thread_local dim3 blockIdx;
inline thread_local dim3 blockDim;
inline thread_local dim3 gridDim;

template <typename Kernel, typename... Args>
void launch(dim3 grid, dim3 block, Kernel kernel, Args&&... args) {
    if (grid.x <= 0 || grid.y <= 0 || grid.z <= 0) {
        throw std::invalid_argument("grid dimensions must be positive");
    }
    if (block.x <= 0 || block.y <= 0 || block.z <= 0) {
        throw std::invalid_argument("block dimensions must be positive");
    }

    gridDim = grid;
    blockDim = block;

    for (int bz = 0; bz < grid.z; ++bz) {
        for (int by = 0; by < grid.y; ++by) {
            for (int bx = 0; bx < grid.x; ++bx) {
                blockIdx = dim3(bx, by, bz);
                for (int tz = 0; tz < block.z; ++tz) {
                    for (int ty = 0; ty < block.y; ++ty) {
                        for (int tx = 0; tx < block.x; ++tx) {
                            threadIdx = dim3(tx, ty, tz);
                            kernel(std::forward<Args>(args)...);
                        }
                    }
                }
            }
        }
    }
}

template <typename Kernel, typename... Args>
void launch_1d(Kernel kernel, int n, int threads_per_block, Args&&... args) {
    if (n < 0) {
        throw std::invalid_argument("n must be non-negative");
    }
    if (threads_per_block <= 0) {
        throw std::invalid_argument("threads_per_block must be positive");
    }

    const int blocks = (n + threads_per_block - 1) / threads_per_block;
    launch(dim3(blocks, 1, 1), dim3(threads_per_block, 1, 1), kernel, std::forward<Args>(args)...);
}

template <typename Kernel, typename... Args>
void launch_2d(Kernel kernel, int width, int height, dim3 threads_per_block, Args&&... args) {
    if (width < 0 || height < 0) {
        throw std::invalid_argument("width and height must be non-negative");
    }
    if (threads_per_block.x <= 0 || threads_per_block.y <= 0 || threads_per_block.z <= 0) {
        throw std::invalid_argument("threads_per_block dimensions must be positive");
    }

    const int blocks_x = (width + threads_per_block.x - 1) / threads_per_block.x;
    const int blocks_y = (height + threads_per_block.y - 1) / threads_per_block.y;
    launch(dim3(blocks_x, blocks_y, 1), threads_per_block, kernel, std::forward<Args>(args)...);
}

inline int global_tid_1d() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

inline int global_x() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

inline int global_y() {
    return blockIdx.y * blockDim.y + threadIdx.y;
}

inline int global_tid_2d(int width) {
    return global_y() * width + global_x();
}

}  // namespace cuda_sim

using cuda_sim::blockDim;
using cuda_sim::blockIdx;
using cuda_sim::dim3;
using cuda_sim::gridDim;
using cuda_sim::threadIdx;

#define __global__
#define __device__
#define __host__
#define __shared__
#define __syncthreads() ((void)0)

constexpr int warpSize = 32;
