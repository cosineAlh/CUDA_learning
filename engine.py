from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from course_data import EXERCISE_BY_ID, EXERCISES


@dataclass
class RunResult:
    ok: bool
    stage: str
    output: str
    compile_command: list[str]
    run_command: list[str] | None = None
    diagnosis: str | None = None


class ExerciseEngine:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.workspace = root / "workspace"
        self.include_dir = root / "include"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.nvcc_path = self.find_nvcc()

    def find_nvcc(self) -> str | None:
        direct = shutil.which("nvcc")
        if direct:
            return direct

        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        candidates = []
        if cuda_home:
            candidates.append(Path(cuda_home) / "bin" / "nvcc")

        candidates.extend(
            [
                Path("/usr/local/cuda/bin/nvcc"),
                Path("/usr/local/cuda-12.8/bin/nvcc"),
                Path("/usr/local/cuda-12/bin/nvcc"),
                Path("/opt/cuda/bin/nvcc"),
            ]
        )

        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        return None

    def uses_real_cuda(self) -> bool:
        return self.nvcc_path is not None

    def runtime_summary(self) -> dict:
        if self.uses_real_cuda():
            return {
                "mode": "cuda",
                "label": "真实 CUDA",
                "compiler": self.nvcc_path,
            }
        return {
            "mode": "emulator",
            "label": "本地模拟器",
            "compiler": shutil.which("g++") or "",
        }

    def list_public_exercises(self) -> list[dict]:
        result = []
        for exercise in EXERCISES:
            result.append(self.get_public_exercise(exercise["id"]))
        return result

    def get_public_exercise(self, exercise_id: str) -> dict:
        exercise = self.require_exercise(exercise_id)
        code = self.load_user_code(exercise_id)
        return {
            "id": exercise["id"],
            "title": exercise["title"],
            "difficulty": exercise["difficulty"],
            "summary": exercise["summary"],
            "diagram": exercise["diagram"],
            "concepts": exercise["concepts"],
            "lesson_html": exercise["lesson_html"],
            "task_html": exercise["task_html"],
            "hints": exercise["hints"],
            "starter_code": exercise["starter_code"],
            "requires_cuda": exercise.get("requires_cuda", False),
            "code": code,
            "runtime": self.runtime_summary(),
        }

    def get_solution(self, exercise_id: str) -> dict:
        exercise = self.require_exercise(exercise_id)
        return {
            "id": exercise["id"],
            "title": exercise["title"],
            "solution_code": exercise["solution_code"],
        }

    def require_exercise(self, exercise_id: str) -> dict:
        if exercise_id not in EXERCISE_BY_ID:
            raise KeyError(f"Unknown exercise: {exercise_id}")
        return EXERCISE_BY_ID[exercise_id]

    def exercise_path(self, exercise_id: str) -> Path:
        return self.workspace / f"{exercise_id}.cu"

    def load_user_code(self, exercise_id: str) -> str:
        path = self.exercise_path(exercise_id)
        if path.exists():
            return path.read_text(encoding="utf-8")
        return self.require_exercise(exercise_id)["starter_code"]

    def save_user_code(self, exercise_id: str, code: str) -> Path:
        self.require_exercise(exercise_id)
        path = self.exercise_path(exercise_id)
        path.write_text(code, encoding="utf-8")
        return path

    def reset_user_code(self, exercise_id: str) -> str:
        starter = self.require_exercise(exercise_id)["starter_code"]
        self.save_user_code(exercise_id, starter)
        return starter

    def build_emulator_source(self, exercise_id: str, code: str) -> tuple[str, int]:
        exercise = self.require_exercise(exercise_id)
        prefix = '#include "cuda_emulator.hpp"\n#include <stdexcept>\n\n'
        source = prefix + f"{code.rstrip()}\n\n{exercise['harness_code']}"
        return source, prefix.count("\n")

    def cuda_common_prefix(self) -> str:
        return """
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

#define CHECK_CUDA(call)                                                          \\
    do {                                                                          \\
        cudaError_t err__ = (call);                                               \\
        if (err__ != cudaSuccess) {                                               \\
            std::ostringstream oss__;                                             \\
            oss__ << "CUDA runtime error: " << cudaGetErrorString(err__)          \\
                  << " at " << __FILE__ << ":" << __LINE__;                       \\
            throw std::runtime_error(oss__.str());                                \\
        }                                                                         \\
    } while (0)

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        if (n > 0) {
            CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(T) * n));
        }
    }

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    T* get() const {
        return ptr;
    }
};

template <typename T>
void copy_to_device(DeviceBuffer<T>& dst, const std::vector<T>& src) {
    if (!src.empty()) {
        CHECK_CUDA(cudaMemcpy(dst.get(), src.data(), sizeof(T) * src.size(), cudaMemcpyHostToDevice));
    }
}

template <typename T>
void copy_to_host(std::vector<T>& dst, const DeviceBuffer<T>& src) {
    if (!dst.empty()) {
        CHECK_CUDA(cudaMemcpy(dst.data(), src.get(), sizeof(T) * dst.size(), cudaMemcpyDeviceToHost));
    }
}

inline void finish_kernel() {
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
}

"""

    def cuda_harness_for(self, exercise_id: str) -> str:
        harnesses = {
            "indexing_1d": """
static void verify_case(int n, int threads_per_block) {
    std::vector<int> out(n, -99);
    DeviceBuffer<int> d_out(n);
    copy_to_device(d_out, out);

    int blocks = (n + threads_per_block - 1) / threads_per_block;
    fill_global_index<<<blocks, threads_per_block>>>(d_out.get(), n);
    finish_kernel();
    copy_to_host(out, d_out);

    for (int i = 0; i < n; ++i) {
        if (out[i] != i) {
            std::ostringstream oss;
            oss << "n=" << n
                << ", threads_per_block=" << threads_per_block
                << ", index " << i
                << " expected " << i
                << " but got " << out[i];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(1, 1);
        verify_case(17, 8);
        verify_case(257, 64);
        std::cout << "PASS: indexing_1d\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "vector_add": """
static void verify_case(int n, int threads_per_block, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> c(n, 0.0f);

    for (int i = 0; i < n; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
    }

    DeviceBuffer<float> d_a(n);
    DeviceBuffer<float> d_b(n);
    DeviceBuffer<float> d_c(n);
    copy_to_device(d_a, a);
    copy_to_device(d_b, b);
    copy_to_device(d_c, c);

    int blocks = (n + threads_per_block - 1) / threads_per_block;
    vector_add<<<blocks, threads_per_block>>>(d_a.get(), d_b.get(), d_c.get(), n);
    finish_kernel();
    copy_to_host(c, d_c);

    for (int i = 0; i < n; ++i) {
        float expected = a[i] + b[i];
        if (std::fabs(c[i] - expected) > 1e-5f) {
            std::ostringstream oss;
            oss << "n=" << n
                << ", threads_per_block=" << threads_per_block
                << ", index " << i
                << " expected " << expected
                << " but got " << c[i];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(8, 4, 1);
        verify_case(129, 32, 7);
        verify_case(513, 128, 42);
        std::cout << "PASS: vector_add\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "saxpy": """
static void verify_case(int n, int threads_per_block, float alpha, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    std::vector<float> x(n);
    std::vector<float> y(n);
    std::vector<float> expected(n);

    for (int i = 0; i < n; ++i) {
        x[i] = dist(rng);
        y[i] = dist(rng);
        expected[i] = alpha * x[i] + y[i];
    }

    DeviceBuffer<float> d_x(n);
    DeviceBuffer<float> d_y(n);
    copy_to_device(d_x, x);
    copy_to_device(d_y, y);

    int blocks = (n + threads_per_block - 1) / threads_per_block;
    saxpy<<<blocks, threads_per_block>>>(alpha, d_x.get(), d_y.get(), n);
    finish_kernel();
    copy_to_host(y, d_y);

    for (int i = 0; i < n; ++i) {
        if (std::fabs(y[i] - expected[i]) > 1e-5f) {
            std::ostringstream oss;
            oss << "n=" << n
                << ", threads_per_block=" << threads_per_block
                << ", index " << i
                << " expected " << expected[i]
                << " but got " << y[i];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(5, 4, 2.0f, 3);
        verify_case(96, 16, -1.5f, 99);
        verify_case(1025, 128, 0.25f, 1234);
        std::cout << "PASS: saxpy\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "matrix_add_2d": """
static void verify_case(int width, int height, dim3 threads_per_block, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

    int n = width * height;
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> c(n, 0.0f);

    for (int i = 0; i < n; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
    }

    DeviceBuffer<float> d_a(n);
    DeviceBuffer<float> d_b(n);
    DeviceBuffer<float> d_c(n);
    copy_to_device(d_a, a);
    copy_to_device(d_b, b);
    copy_to_device(d_c, c);

    dim3 blocks((width + threads_per_block.x - 1) / threads_per_block.x,
                (height + threads_per_block.y - 1) / threads_per_block.y);
    matrix_add_2d<<<blocks, threads_per_block>>>(d_a.get(), d_b.get(), d_c.get(), width, height);
    finish_kernel();
    copy_to_host(c, d_c);

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            int idx = row * width + col;
            float expected = a[idx] + b[idx];
            if (std::fabs(c[idx] - expected) > 1e-5f) {
                std::ostringstream oss;
                oss << "width=" << width
                    << ", height=" << height
                    << ", row=" << row
                    << ", col=" << col
                    << ", expected " << expected
                    << " but got " << c[idx];
                throw std::runtime_error(oss.str());
            }
        }
    }
}

int main() {
    try {
        verify_case(3, 2, dim3(2, 2, 1), 5);
        verify_case(17, 9, dim3(8, 4, 1), 11);
        verify_case(64, 33, dim3(16, 8, 1), 21);
        std::cout << "PASS: matrix_add_2d\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "grid_stride_loop": """
static void verify_case(int n, int blocks, int threads_per_block) {
    std::vector<int> out(n, 0);
    DeviceBuffer<int> d_out(n);
    copy_to_device(d_out, out);

    visit_with_grid_stride<<<blocks, threads_per_block>>>(d_out.get(), n);
    finish_kernel();
    copy_to_host(out, d_out);

    for (int i = 0; i < n; ++i) {
        if (out[i] != 1) {
            std::ostringstream oss;
            oss << "n=" << n
                << ", blocks=" << blocks
                << ", threads_per_block=" << threads_per_block
                << ", index " << i
                << " expected 1 but got " << out[i];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(513, 4, 32);
        verify_case(4097, 7, 64);
        verify_case(12345, 5, 96);
        std::cout << "PASS: grid_stride_loop\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "row_sum": """
static void verify_case(int width, int height, int threads_per_block, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    int n = width * height;
    std::vector<float> matrix(n);
    std::vector<float> sums(height, 0.0f);

    for (int i = 0; i < n; ++i) {
        matrix[i] = dist(rng);
    }

    DeviceBuffer<float> d_matrix(n);
    DeviceBuffer<float> d_sums(height);
    copy_to_device(d_matrix, matrix);
    copy_to_device(d_sums, sums);

    int blocks = (height + threads_per_block - 1) / threads_per_block;
    row_sum<<<blocks, threads_per_block>>>(d_matrix.get(), d_sums.get(), width, height);
    finish_kernel();
    copy_to_host(sums, d_sums);

    for (int row = 0; row < height; ++row) {
        float expected = 0.0f;
        for (int col = 0; col < width; ++col) {
            expected += matrix[row * width + col];
        }
        if (std::fabs(sums[row] - expected) > 1e-5f) {
            std::ostringstream oss;
            oss << "width=" << width
                << ", height=" << height
                << ", row=" << row
                << " expected " << expected
                << " but got " << sums[row];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(4, 3, 4, 8);
        verify_case(19, 17, 8, 31);
        verify_case(64, 65, 16, 123);
        std::cout << "PASS: row_sum\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "cuda_launch_pipeline": """
static void verify_case(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-9.0f, 9.0f);

    std::vector<float> host_in(n);
    std::vector<float> host_out(n, 0.0f);

    for (int i = 0; i < n; ++i) {
        host_in[i] = dist(rng);
    }

    run_square_pipeline(host_in, host_out);

    for (int i = 0; i < n; ++i) {
        float expected = host_in[i] * host_in[i];
        if (std::fabs(host_out[i] - expected) > 1e-5f) {
            std::ostringstream oss;
            oss << "n=" << n
                << ", index " << i
                << " expected " << expected
                << " but got " << host_out[i];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(7, 13);
        verify_case(257, 21);
        verify_case(4099, 99);
        std::cout << "PASS: cuda_launch_pipeline\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "shared_block_reverse": """
static void verify_case(int blocks, int threads_per_block) {
    int n = blocks * threads_per_block;
    std::vector<int> host_in(n);
    std::vector<int> host_out(n, -1);

    for (int i = 0; i < n; ++i) {
        host_in[i] = i;
    }

    DeviceBuffer<int> d_in(n);
    DeviceBuffer<int> d_out(n);
    copy_to_device(d_in, host_in);
    copy_to_device(d_out, host_out);

    block_reverse<<<blocks, threads_per_block>>>(d_in.get(), d_out.get(), n);
    finish_kernel();
    copy_to_host(host_out, d_out);

    for (int block = 0; block < blocks; ++block) {
        int start = block * threads_per_block;
        for (int local = 0; local < threads_per_block; ++local) {
            int idx = start + local;
            int expected = start + (threads_per_block - 1 - local);
            if (host_out[idx] != expected) {
                std::ostringstream oss;
                oss << "block=" << block
                    << ", local=" << local
                    << ", expected " << expected
                    << " but got " << host_out[idx];
                throw std::runtime_error(oss.str());
            }
        }
    }
}

int main() {
    try {
        verify_case(2, 8);
        verify_case(4, 16);
        verify_case(3, 32);
        std::cout << "PASS: shared_block_reverse\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "parallel_reduction": """
static void verify_case(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> host_in(n);
    float expected = 0.0f;
    for (int i = 0; i < n; ++i) {
        host_in[i] = dist(rng);
        expected += host_in[i];
    }

    float got = run_parallel_reduce(host_in);
    if (std::fabs(got - expected) > 1e-3f) {
        std::ostringstream oss;
        oss << "n=" << n
            << ", expected " << expected
            << " but got " << got;
        throw std::runtime_error(oss.str());
    }
}

int main() {
    try {
        verify_case(17, 2);
        verify_case(4096, 7);
        verify_case(12345, 17);
        std::cout << "PASS: parallel_reduction\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "atomic_histogram": """
static void verify_case(int n, int num_bins, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, num_bins - 1);

    std::vector<int> host_values(n);
    std::vector<int> host_bins(num_bins, 0);
    std::vector<int> expected(num_bins, 0);

    for (int i = 0; i < n; ++i) {
        int value = dist(rng);
        host_values[i] = value;
        expected[value] += 1;
    }

    run_histogram(host_values, host_bins, num_bins);

    for (int i = 0; i < num_bins; ++i) {
        if (host_bins[i] != expected[i]) {
            std::ostringstream oss;
            oss << "bin=" << i
                << ", expected " << expected[i]
                << " but got " << host_bins[i];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(31, 8, 3);
        verify_case(4096, 16, 7);
        verify_case(12345, 32, 17);
        std::cout << "PASS: atomic_histogram\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "tiled_matmul": """
static void verify_case(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> A(n * n);
    std::vector<float> B(n * n);
    std::vector<float> C(n * n, 0.0f);
    std::vector<float> expected(n * n, 0.0f);

    for (int i = 0; i < n * n; ++i) {
        A[i] = dist(rng);
        B[i] = dist(rng);
    }

    DeviceBuffer<float> d_A(n * n);
    DeviceBuffer<float> d_B(n * n);
    DeviceBuffer<float> d_C(n * n);
    copy_to_device(d_A, A);
    copy_to_device(d_B, B);
    copy_to_device(d_C, C);

    dim3 threads(16, 16);
    dim3 blocks((n + 15) / 16, (n + 15) / 16);
    tiled_matmul_kernel<<<blocks, threads>>>(d_A.get(), d_B.get(), d_C.get(), n);
    finish_kernel();
    copy_to_host(C, d_C);

    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (int k = 0; k < n; ++k) {
                acc += A[row * n + k] * B[k * n + col];
            }
            expected[row * n + col] = acc;
        }
    }

    for (int i = 0; i < n * n; ++i) {
        if (std::fabs(C[i] - expected[i]) > 1e-3f) {
            std::ostringstream oss;
            oss << "index=" << i
                << ", expected " << expected[i]
                << " but got " << C[i];
            throw std::runtime_error(oss.str());
        }
    }
}

int main() {
    try {
        verify_case(8, 5);
        verify_case(16, 11);
        verify_case(23, 19);
        std::cout << "PASS: tiled_matmul\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "tiled_transpose": """
static void verify_case(int width, int height, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    std::vector<float> in(width * height);
    std::vector<float> out(width * height, 0.0f);

    for (int i = 0; i < width * height; ++i) {
        in[i] = dist(rng);
    }

    DeviceBuffer<float> d_in(width * height);
    DeviceBuffer<float> d_out(width * height);
    copy_to_device(d_in, in);
    copy_to_device(d_out, out);

    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16, (height + 15) / 16);
    transpose_tiled_kernel<<<blocks, threads>>>(d_in.get(), d_out.get(), width, height);
    finish_kernel();
    copy_to_host(out, d_out);

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            float expected = in[row * width + col];
            float got = out[col * height + row];
            if (std::fabs(got - expected) > 1e-5f) {
                std::ostringstream oss;
                oss << "row=" << row
                    << ", col=" << col
                    << ", expected " << expected
                    << " but got " << got;
                throw std::runtime_error(oss.str());
            }
        }
    }
}

int main() {
    try {
        verify_case(5, 3, 2);
        verify_case(16, 16, 7);
        verify_case(31, 19, 13);
        std::cout << "PASS: tiled_transpose\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "padded_transpose": """
static void verify_case(int width, int height, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    std::vector<float> in(width * height);
    std::vector<float> out(width * height, 0.0f);

    for (int i = 0; i < width * height; ++i) {
        in[i] = dist(rng);
    }

    DeviceBuffer<float> d_in(width * height);
    DeviceBuffer<float> d_out(width * height);
    copy_to_device(d_in, in);
    copy_to_device(d_out, out);

    dim3 threads(16, 16);
    dim3 blocks((width + 15) / 16, (height + 15) / 16);
    padded_transpose_kernel<<<blocks, threads>>>(d_in.get(), d_out.get(), width, height);
    finish_kernel();
    copy_to_host(out, d_out);

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            float expected = in[row * width + col];
            float got = out[col * height + row];
            if (std::fabs(got - expected) > 1e-5f) {
                std::ostringstream oss;
                oss << "row=" << row
                    << ", col=" << col
                    << ", expected " << expected
                    << " but got " << got;
                throw std::runtime_error(oss.str());
            }
        }
    }
}

int main() {
    try {
        verify_case(7, 5, 4);
        verify_case(16, 16, 9);
        verify_case(29, 21, 15);
        std::cout << "PASS: padded_transpose\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "warp_shuffle_reduce": """
static void verify_case(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    std::vector<float> in(n);
    for (int i = 0; i < n; ++i) {
        in[i] = dist(rng);
    }

    float expected = 0.0f;
    for (float value : in) {
        expected += value;
    }

    float got = run_block_shuffle_reduce(in);
    if (std::fabs(got - expected) > 1e-3f) {
        std::ostringstream oss;
        oss << "n=" << n
            << ", expected " << expected
            << " but got " << got;
        throw std::runtime_error(oss.str());
    }
}

int main() {
    try {
        verify_case(17, 3);
        verify_case(256, 7);
        verify_case(777, 19);
        std::cout << "PASS: warp_shuffle_reduce\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
            "cuda_event_benchmark": """
static void verify_case(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    std::vector<float> host_in(n);
    std::vector<float> host_out(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        host_in[i] = dist(rng);
    }

    BenchmarkResult result = benchmark_scale_kernels(host_in, host_out);

    for (int i = 0; i < n; ++i) {
        float expected = host_in[i] * 2.0f;
        if (std::fabs(host_out[i] - expected) > 1e-5f) {
            std::ostringstream oss;
            oss << "index=" << i
                << ", expected " << expected
                << " but got " << host_out[i];
            throw std::runtime_error(oss.str());
        }
    }

    if (!std::isfinite(result.naive_ms) || !std::isfinite(result.optimized_ms) ||
        result.naive_ms < 0.0f || result.optimized_ms < 0.0f) {
        throw std::runtime_error("benchmark timing result is invalid");
    }

    float speedup = result.optimized_ms > 0.0f ? result.naive_ms / result.optimized_ms : 0.0f;
    std::cout << "BENCHMARK naive_ms=" << result.naive_ms
              << " optimized_ms=" << result.optimized_ms
              << " speedup=" << speedup << "\\n";
}

int main() {
    try {
        verify_case(1 << 16, 5);
        verify_case(1 << 18, 11);
        std::cout << "PASS: cuda_event_benchmark\\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << "\\n";
        return 1;
    }
}
""",
        }
        return harnesses[exercise_id]

    def build_cuda_source(self, exercise_id: str, code: str) -> tuple[str, int]:
        prefix = self.cuda_common_prefix()
        source = prefix + "\n" + code.rstrip() + "\n\n" + self.cuda_harness_for(exercise_id)
        return source, prefix.count("\n") + 1

    def explain_compile_error(self, code: str, compiler_output: str, prefix_line_count: int) -> str:
        code_lines = code.splitlines()
        user_line = None
        compiler_detail = None

        for line in compiler_output.splitlines():
            match = re.search(r":(\d+):(?:(\d+):)?\s+error:\s+(.*)", line)
            if match:
                compiler_line = int(match.group(1))
                compiler_detail = match.group(3).strip()
                candidate = compiler_line - prefix_line_count
                if 1 <= candidate <= max(len(code_lines), 1):
                    user_line = candidate
                break

        if compiler_detail is None:
            compiler_detail = compiler_output.splitlines()[0].strip() if compiler_output.strip() else "编译器没有返回明确的错误信息。"

        detail_lower = (
            compiler_detail.lower()
            .replace("‘", "'")
            .replace("’", "'")
            .replace("“", '"')
            .replace("”", '"')
        )
        suggestion = "先看第一条 error，通常真正的问题就在那里。"

        patterns = [
            ("was not declared in this scope", "有变量名没有定义，或者名字拼错了。检查这一行用到的变量名是不是和上面完全一致。"),
            ("expected ';'", "这一行附近大概率少了分号 `;`。C/C++ / CUDA 一行语句结束后通常都需要分号。"),
            ("expected ',' or ';' before", "这一行前一条语句大概率没有正常结束。最常见的原因是上一行少了分号 `;`。"),
            ("expected primary-expression", "这里缺了一段合法表达式。常见原因是把右边的计算式漏写了，或者括号里是空的。"),
            ("expected ')' before", "括号没有配对好。重点检查这一行和上一行的 `(`、`)`。"),
            ("expected '}' at end of input", "大括号没有配对完成。通常是前面少写了一个 `}`。"),
            ("identifier", "某个名字编译器不认识。检查拼写、变量是否定义过、或者是不是把 CUDA 内建变量名字写错了。"),
            ("cannot convert", "类型对不上。你可能把 `int`、`float`、指针，或者数组参数的位置写错了。"),
            ("invalid conversion", "类型转换不合法。先检查函数参数和左右两边的数据类型。"),
            ("no matching function for call to", "函数调用的参数个数或类型不对。检查你传进去的参数顺序和数量。"),
            ("lvalue required as left operand of assignment", "赋值号左边不是一个可写的位置。常见原因是把表达式写在了等号左边。"),
            ("expected initializer before", "这行前面的语法结构不完整，常见原因是少分号、少类型名，或者上一行没收干净。"),
        ]

        for needle, message in patterns:
            if needle in detail_lower:
                suggestion = message
                break

        parts = ["中文解释"]
        if user_line is not None:
            parts.append(f"- 大概率出错位置：你代码的第 {user_line} 行附近。")
            if 1 <= user_line <= len(code_lines):
                parts.append(f"- 这一行内容：{code_lines[user_line - 1].strip() or '(空行)'}")
        parts.append(f"- 编译器原话：{compiler_detail}")
        parts.append(f"- 你现在先检查：{suggestion}")
        return "\n".join(parts)

    def run_submission(self, exercise_id: str, code: str, persist: bool = True) -> RunResult:
        if persist:
            self.save_user_code(exercise_id, code)

        exercise = self.require_exercise(exercise_id)
        if exercise.get("requires_cuda", False) and not self.uses_real_cuda():
            return RunResult(
                ok=False,
                stage="environment",
                output="这道题需要真实 CUDA 工具链（nvcc + GPU）才能运行。",
                compile_command=[],
            )

        if self.uses_real_cuda():
            compiler = self.nvcc_path
            source, prefix_line_count = self.build_cuda_source(exercise_id, code)
            compile_command_builder = lambda source_path, binary_path: [
                compiler,
                "-std=c++17",
                "-O2",
                str(source_path),
                "-o",
                str(binary_path),
            ]
            env_error = "没有找到 nvcc，无法进行真实 CUDA 编译。"
        else:
            compiler = shutil.which("g++")
            source, prefix_line_count = self.build_emulator_source(exercise_id, code)
            compile_command_builder = lambda source_path, binary_path: [
                compiler,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-I",
                str(self.include_dir),
                str(source_path),
                "-o",
                str(binary_path),
            ]
            env_error = "没有找到 g++，无法编译练习。"

        if not compiler:
            return RunResult(
                ok=False,
                stage="environment",
                output=env_error,
                compile_command=[],
            )

        with tempfile.TemporaryDirectory(prefix=f"cuda_learn_{exercise_id}_") as temp_dir:
            temp_path = Path(temp_dir)
            source_path = temp_path / ("submission.cu" if self.uses_real_cuda() else "submission.cpp")
            binary_path = temp_path / "submission.out"
            source_path.write_text(source, encoding="utf-8")

            compile_command = compile_command_builder(source_path, binary_path)
            compile_run = subprocess.run(
                compile_command,
                capture_output=True,
                text=True,
                timeout=90 if self.uses_real_cuda() else 20,
                cwd=self.root,
            )
            if compile_run.returncode != 0:
                full_output = (compile_run.stdout + compile_run.stderr).strip()
                return RunResult(
                    ok=False,
                    stage="compile",
                    output=full_output,
                    compile_command=compile_command,
                    diagnosis=self.explain_compile_error(code, full_output, prefix_line_count),
                )

            run_command = [str(binary_path)]
            execute_run = subprocess.run(
                run_command,
                capture_output=True,
                text=True,
                timeout=30,
                cwd=self.root,
            )
            combined_output = (execute_run.stdout + execute_run.stderr).strip()
            return RunResult(
                ok=execute_run.returncode == 0,
                stage="run" if execute_run.returncode == 0 else "test",
                output=combined_output or "程序没有输出。",
                compile_command=compile_command,
                run_command=run_command,
            )

    def smoke_test(self) -> list[tuple[str, RunResult]]:
        results = []
        for exercise in EXERCISES:
            result = self.run_submission(exercise["id"], exercise["solution_code"], persist=False)
            results.append((exercise["id"], result))
        return results


def result_to_json(result: RunResult) -> dict:
    return {
        "ok": result.ok,
        "stage": result.stage,
        "output": result.output,
        "compile_command": result.compile_command,
        "run_command": result.run_command,
        "diagnosis": result.diagnosis,
    }


def pretty_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
