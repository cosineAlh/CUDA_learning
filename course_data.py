from __future__ import annotations

from textwrap import dedent


EXERCISES = [
    {
        "id": "indexing_1d",
        "title": "1D 线程索引",
        "difficulty": "入门",
        "summary": "从最基础的地方开始：先学会“当前这个线程到底该处理哪个数组位置”。",
        "concepts": ["threadIdx.x", "blockIdx.x", "blockDim.x", "越界保护"],
        "lesson_html": dedent(
            """
            <p>如果你是第一次学 CUDA，可以先只记住一句话：<strong>每个线程都要先找到自己负责的数据位置</strong>。</p>
            <p>你可以把数组想成一排格子，把线程想成很多小工人。每个工人开工前，第一件事不是计算，而是先确认“我负责第几个格子”。这个格子编号，就是我们常说的 <code>idx</code>。</p>
            <p>在最常见的一维场景里，CUDA 会把线程分成很多组：</p>
            <ul>
              <li><code>threadIdx.x</code>：当前线程在自己这组里的编号</li>
              <li><code>blockIdx.x</code>：当前这一组是第几组</li>
              <li><code>blockDim.x</code>：每一组里一共有多少个线程</li>
            </ul>
            <p>所以全局下标的公式是：</p>
            <pre><code>int idx = blockIdx.x * blockDim.x + threadIdx.x;</code></pre>
            <p>可以手算一个例子：</p>
            <ul>
              <li>如果每个 block 有 8 个线程，也就是 <code>blockDim.x = 8</code></li>
              <li>当前线程在第 2 个 block，也就是 <code>blockIdx.x = 2</code></li>
              <li>它在这个 block 里的编号是 3，也就是 <code>threadIdx.x = 3</code></li>
            </ul>
            <p>那么它的全局编号就是 <code>2 * 8 + 3 = 19</code>，也就是说它负责第 19 个元素。</p>
            <p>为什么还要写 <code>if (idx &lt; n)</code>？因为实际开出来的线程数，经常会比数组长度稍微多一点。多出来的线程必须停下来，不能乱访问数组外面的内存。</p>
            <p>这题的重点只有一个：<strong>先把索引公式写对</strong>。后面几乎每一题，都会在这个公式上继续叠东西。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>这题请你做两步：</p>
            <ol>
              <li>算出当前线程的全局编号 <code>idx</code></li>
              <li>如果它没有越界，就把这个编号写进 <code>out[idx]</code></li>
            </ol>
            <p>做完后，理想结果应该是：</p>
            <pre><code>out[0] = 0
out[1] = 1
out[2] = 2
...</code></pre>
            <p>也就是每个位置都写回它自己的下标。</p>
            """
        ).strip(),
        "hints": [
            "先不要想复杂，`idx` 就是“这个线程负责第几个元素”。",
            "公式固定是 `blockIdx.x * blockDim.x + threadIdx.x`。",
            "写入前先检查 `idx < n`，这是避免越界的标准写法。",
        ],
        "starter_code": dedent(
            """
            __global__ void fill_global_index(int* out, int n) {
                int idx = 0;  // TODO: 计算全局线程索引
                if (idx < n) {
                    out[idx] = -1;  // TODO: 改成正确的值
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void fill_global_index(int* out, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    out[idx] = idx;
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": dedent(
            """
            #include <iostream>
            #include <sstream>
            #include <vector>

            static void verify_case(int n, int threads_per_block) {
                std::vector<int> out(n, -99);
                cuda_sim::launch_1d(fill_global_index, n, threads_per_block, out.data(), n);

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
            """
        ).strip()
        + "\n",
    },
    {
        "id": "vector_add",
        "title": "向量加法",
        "difficulty": "入门",
        "summary": "把上一题的索引公式真正用起来，完成最经典的 CUDA 第一题：逐元素相加。",
        "concepts": ["并行映射", "bounds check", "float 数组"],
        "lesson_html": dedent(
            """
            <p>这一题是 CUDA 教学里最经典的起点，因为它非常适合建立“一个线程处理一个元素”的感觉。</p>
            <p>假设你有三个数组：</p>
            <pre><code>a = [1, 2, 3]
b = [4, 5, 6]
c = [?, ?, ?]</code></pre>
            <p>我们希望最后得到：</p>
            <pre><code>c = [5, 7, 9]</code></pre>
            <p>如果用 CPU 的普通写法，你可能会写一个 for-loop：</p>
            <pre><code>for (int i = 0; i &lt; n; ++i) {
    c[i] = a[i] + b[i];
}</code></pre>
            <p>CUDA 的思路是把这个循环“拆开”：不是一个线程做完所有 <code>i</code>，而是很多线程同时工作，每个线程只负责一个 <code>idx</code>。</p>
            <p>所以 kernel 里的核心流程其实很简单：</p>
            <ol>
              <li>先算出当前线程的 <code>idx</code></li>
              <li>确认 <code>idx</code> 没越界</li>
              <li>只处理这一项：<code>c[idx] = a[idx] + b[idx]</code></li>
            </ol>
            <p>你可以把它理解成：CPU 是“一个人按顺序加完整个数组”，CUDA 是“很多人同时加不同位置”。</p>
            <p>这题的关键不是数学，而是建立映射关系：<strong>线程 idx 对应数组位置 idx</strong>。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全 kernel，让输出数组 <code>c</code> 成为 <code>a</code> 和 <code>b</code> 的逐元素和。</p>
            <p>建议按下面顺序写：</p>
            <ol>
              <li>先照抄上一题的索引公式</li>
              <li>写上 <code>if (idx &lt; n)</code></li>
              <li>把占位的 <code>0.0f</code> 改成 <code>a[idx] + b[idx]</code></li>
            </ol>
            """
        ).strip(),
        "hints": [
            "这题没有新公式，还是先算 `idx`。",
            "把 CPU 版 `for (i)` 想成 CUDA 版“当前线程只管自己的 i”。",
            "别忘了 `c[idx]` 写的是和，不是只写 `a[idx]` 或 `b[idx]`。",
        ],
        "starter_code": dedent(
            """
            __global__ void vector_add(const float* a, const float* b, float* c, int n) {
                int idx = 0;  // TODO: 计算全局线程索引
                if (idx < n) {
                    c[idx] = 0.0f;  // TODO: 改成 a[idx] + b[idx]
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void vector_add(const float* a, const float* b, float* c, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    c[idx] = a[idx] + b[idx];
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": dedent(
            """
            #include <cmath>
            #include <iostream>
            #include <random>
            #include <sstream>
            #include <vector>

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

                cuda_sim::launch_1d(vector_add, n, threads_per_block, a.data(), b.data(), c.data(), n);

                for (int i = 0; i < n; ++i) {
                    const float expected = a[i] + b[i];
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
            """
        ).strip()
        + "\n",
    },
    {
        "id": "saxpy",
        "title": "SAXPY",
        "difficulty": "基础",
        "summary": "在逐元素相加的基础上，再加一个系数 `alpha`，学会看懂带参数的线性代数 kernel。",
        "concepts": ["kernel 参数", "读写同一输出数组", "线性代数基础"],
        "lesson_html": dedent(
            """
            <p>这题的名字看起来有点吓人，其实内容并不复杂。SAXPY 的意思是：</p>
            <pre><code>y[i] = alpha * x[i] + y[i]</code></pre>
            <p>如果你把它拆开看，它只是“先乘，再加，再写回去”。</p>
            <p>比如：</p>
            <pre><code>alpha = 2
x = [1, 2, 3]
y = [10, 20, 30]</code></pre>
            <p>更新后就是：</p>
            <pre><code>y = [12, 24, 36]</code></pre>
            <p>和上一题相比，这题真正新增的只有两点：</p>
            <ul>
              <li>多了一个标量参数 <code>alpha</code></li>
              <li>结果不是写到新数组，而是直接写回 <code>y</code></li>
            </ul>
            <p>所以线程内部的流程仍然一样：</p>
            <ol>
              <li>算出 <code>idx</code></li>
              <li>判断是否越界</li>
              <li>更新当前位置的值</li>
            </ol>
            <p>这题很适合你练习一种稳定习惯：<strong>先把索引写对，再去写真正的计算式</strong>。这样调试会轻松很多。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全 kernel，完成这句更新：</p>
            <pre><code>y[idx] = alpha * x[idx] + y[idx];</code></pre>
            <p>注意这里的结果要写回 <code>y[idx]</code> 本身，不是写到别的数组。</p>
            """
        ).strip(),
        "hints": [
            "第一步还是 `idx = blockIdx.x * blockDim.x + threadIdx.x`。",
            "看到 `alpha` 不要慌，它只是一个普通数字参数。",
            "右边的 `y[idx]` 是旧值，左边的 `y[idx]` 是更新后的新值。",
        ],
        "starter_code": dedent(
            """
            __global__ void saxpy(float alpha, const float* x, float* y, int n) {
                int idx = 0;  // TODO: 计算全局线程索引
                if (idx < n) {
                    y[idx] = 0.0f;  // TODO: 改成 alpha * x[idx] + y[idx]
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void saxpy(float alpha, const float* x, float* y, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    y[idx] = alpha * x[idx] + y[idx];
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": dedent(
            """
            #include <cmath>
            #include <iostream>
            #include <random>
            #include <sstream>
            #include <vector>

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

                cuda_sim::launch_1d(saxpy, n, threads_per_block, alpha, x.data(), y.data(), n);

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
            """
        ).strip()
        + "\n",
    },
    {
        "id": "matrix_add_2d",
        "title": "2D 矩阵加法",
        "difficulty": "基础",
        "summary": "从一维数组走到二维矩阵，学会先算列坐标、再算行坐标、最后再压回一维下标。",
        "concepts": ["threadIdx.y", "blockIdx.y", "row-major", "2D launch"],
        "lesson_html": dedent(
            """
            <p>前面几题里，我们一直只处理一排数据，也就是一维数组。现在开始看二维矩阵。</p>
            <p>你可以把矩阵想成一个表格，有“行”和“列”。比如一个 3 行 4 列的矩阵，位置通常写成：</p>
            <pre><code>(row, col)</code></pre>
            <p>在 CUDA 里，这时线程也会有两个方向的坐标：</p>
            <ul>
              <li><code>threadIdx.x</code> / <code>blockIdx.x</code> 负责列方向</li>
              <li><code>threadIdx.y</code> / <code>blockIdx.y</code> 负责行方向</li>
            </ul>
            <p>所以二维坐标通常这样算：</p>
            <pre><code>int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;</code></pre>
            <p>但是数组在内存里最终还是一条线排开的，所以你还要把二维坐标压平回一维下标：</p>
            <pre><code>int idx = row * width + col;</code></pre>
            <p>这里的 <code>width</code> 是每一行有多少列。这个公式非常重要，因为它对应的是 C/C++ 最常见的行优先存储方式。</p>
            <p>你可以手算一下：如果 <code>width = 5</code>，当前元素在第 2 行第 3 列，那么它的一维位置就是 <code>2 * 5 + 3 = 13</code>。</p>
            <p>这题其实是在练三件事：</p>
            <ol>
              <li>会算 <code>row</code></li>
              <li>会算 <code>col</code></li>
              <li>会把二维位置转成一维数组下标</li>
            </ol>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全 kernel，完成二维矩阵逐元素加法：</p>
            <pre><code>c[row, col] = a[row, col] + b[row, col]</code></pre>
            <p>建议按这个顺序写：</p>
            <ol>
              <li>先写 <code>col</code></li>
              <li>再写 <code>row</code></li>
              <li>检查 <code>row &lt; height &amp;&amp; col &lt; width</code></li>
              <li>最后算 <code>idx = row * width + col</code></li>
            </ol>
            """
        ).strip(),
        "hints": [
            "这题最容易错的是把 `row` 和 `col` 写反。",
            "展平公式固定是 `row * width + col`，不是 `col * width + row`。",
            "二维越界判断要同时检查 `row` 和 `col`。",
        ],
        "starter_code": dedent(
            """
            __global__ void matrix_add_2d(const float* a, const float* b, float* c, int width, int height) {
                int col = 0;  // TODO: 计算列坐标
                int row = 0;  // TODO: 计算行坐标
                if (row < height && col < width) {
                    int idx = 0;  // TODO: 展平二维坐标
                    c[idx] = 0.0f;  // TODO: 改成 a[idx] + b[idx]
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void matrix_add_2d(const float* a, const float* b, float* c, int width, int height) {
                int col = blockIdx.x * blockDim.x + threadIdx.x;
                int row = blockIdx.y * blockDim.y + threadIdx.y;
                if (row < height && col < width) {
                    int idx = row * width + col;
                    c[idx] = a[idx] + b[idx];
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": dedent(
            """
            #include <cmath>
            #include <iostream>
            #include <random>
            #include <sstream>
            #include <vector>

            static void verify_case(int width, int height, dim3 threads_per_block, unsigned seed) {
                std::mt19937 rng(seed);
                std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

                const int n = width * height;
                std::vector<float> a(n);
                std::vector<float> b(n);
                std::vector<float> c(n, 0.0f);

                for (int i = 0; i < n; ++i) {
                    a[i] = dist(rng);
                    b[i] = dist(rng);
                }

                cuda_sim::launch_2d(matrix_add_2d, width, height, threads_per_block, a.data(), b.data(), c.data(), width, height);

                for (int row = 0; row < height; ++row) {
                    for (int col = 0; col < width; ++col) {
                        const int idx = row * width + col;
                        const float expected = a[idx] + b[idx];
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
            """
        ).strip()
        + "\n",
    },
    {
        "id": "grid_stride_loop",
        "title": "Grid-Stride Loop",
        "difficulty": "进阶",
        "summary": "学会让一个线程处理不止一个元素，这是 CUDA 里很常见也很实用的写法。",
        "concepts": ["stride", "gridDim.x", "blockDim.x", "多轮覆盖数据"],
        "lesson_html": dedent(
            """
            <p>到目前为止，我们默认“一个线程处理一个元素”。这个想法很适合入门，但真实程序里经常不够灵活。</p>
            <p>如果数组特别大，而你开的线程数没有那么多，就需要让同一个线程处理多个位置。</p>
            <p>做法是：线程先从自己的起点 <code>idx</code> 开始，然后每次往后跳固定步长 <code>stride</code>：</p>
            <pre><code>int idx = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;
for (int i = idx; i &lt; n; i += stride) {
    ...
}</code></pre>
            <p>这里的 <code>stride</code> 可以理解成“整个 grid 一共开了多少个线程”。如果总共有 256 个线程，那么线程 0 就处理位置 0、256、512...；线程 1 就处理 1、257、513...</p>
            <p>这样做的好处是：不管数据多长，线程都能像接力一样把所有元素覆盖掉。</p>
            <p>对小白来说，这题最重要的直觉是：<strong>线程不一定只干一次活，它也可以按固定间隔重复干很多次</strong>。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全 kernel，让每个线程把它负责到的所有位置都执行一次：</p>
            <pre><code>out[i] += 1;</code></pre>
            <p>为什么测试目标是“所有位置最后都等于 1”？因为这代表：</p>
            <ul>
              <li>没有漏掉元素</li>
              <li>也没有重复处理同一个元素</li>
            </ul>
            """
        ).strip(),
        "hints": [
            "起点 `idx` 还是老公式，没有变。",
            "步长 `stride` 不是数组长度，而是 `blockDim.x * gridDim.x`。",
            "如果你的代码让某些位置还是 0，通常是漏处理了；如果某些位置变成 2，通常是步长或循环写错了。",
        ],
        "starter_code": dedent(
            """
            __global__ void visit_with_grid_stride(int* out, int n) {
                int idx = 0;     // TODO: 计算起始索引
                int stride = 0;  // TODO: 计算步长
                for (int i = idx; i < n; i += stride) {
                    out[i] += 1;
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void visit_with_grid_stride(int* out, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                int stride = blockDim.x * gridDim.x;
                for (int i = idx; i < n; i += stride) {
                    out[i] += 1;
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": dedent(
            """
            #include <iostream>
            #include <sstream>
            #include <vector>

            static void verify_case(int n, int blocks, int threads_per_block) {
                std::vector<int> out(n, 0);
                cuda_sim::launch(dim3(blocks, 1, 1), dim3(threads_per_block, 1, 1), visit_with_grid_stride, out.data(), n);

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
            """
        ).strip()
        + "\n",
    },
    {
        "id": "row_sum",
        "title": "行归约基础",
        "difficulty": "进阶",
        "summary": "先不用 shared memory，先学会“一个线程处理一整行”这种很重要的并行思路。",
        "concepts": ["one thread per row", "row-major", "reduction warm-up"],
        "lesson_html": dedent(
            """
            <p>很多初学者一听到 reduction 就紧张，其实它最核心的意思很朴素：<strong>把很多值合并成一个值</strong>。</p>
            <p>比如一行里有 8 个数，把它们全部加起来，最后得到一个总和，这就是最简单的 reduction。</p>
            <p>为了先把思路学明白，这题故意不追求高性能。我们让：</p>
            <ul>
              <li>一个线程负责一整行</li>
              <li>这个线程自己在行内写一个普通 for-loop</li>
            </ul>
            <p>也就是说，线程先找到自己负责的 <code>row</code>，然后把这一行的所有列都扫一遍：</p>
            <pre><code>float acc = 0.0f;
for (int col = 0; col &lt; width; ++col) {
    acc += matrix[row * width + col];
}</code></pre>
            <p>这里你要再次熟悉 <code>row * width + col</code> 这个行优先公式。它表示：先跳过前面整整 <code>row</code> 行，再在当前行内向右移动 <code>col</code> 个位置。</p>
            <p>虽然这还不是最快的 reduction，但它很适合打基础，因为你会真正理解：</p>
            <ol>
              <li>线程不一定只处理一个元素</li>
              <li>并行和串行可以混合使用</li>
              <li>归约本质上是在做“累加器 acc”</li>
            </ol>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全 kernel，把矩阵每一行的元素和写到 <code>row_sums[row]</code>。</p>
            <p>推荐写法：</p>
            <ol>
              <li>先算当前线程负责的行号 <code>row</code></li>
              <li>如果 <code>row &lt; height</code>，创建一个累加器 <code>acc</code></li>
              <li>遍历这一行所有列，把元素不断加到 <code>acc</code></li>
              <li>最后把结果写回 <code>row_sums[row]</code></li>
            </ol>
            """
        ).strip(),
        "hints": [
            "这题的 `row` 仍然是一维索引：`blockIdx.x * blockDim.x + threadIdx.x`。",
            "行内第 `col` 个元素的位置是 `matrix[row * width + col]`。",
            "先别管并行优化，先把“这一行怎么求和”写正确。",
        ],
        "starter_code": dedent(
            """
            __global__ void row_sum(const float* matrix, float* row_sums, int width, int height) {
                int row = 0;  // TODO: 计算当前线程负责的行号
                if (row < height) {
                    float acc = 0.0f;
                    for (int col = 0; col < width; ++col) {
                        acc += 0.0f;  // TODO: 改成当前行的第 col 个元素
                    }
                    row_sums[row] = acc;
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void row_sum(const float* matrix, float* row_sums, int width, int height) {
                int row = blockIdx.x * blockDim.x + threadIdx.x;
                if (row < height) {
                    float acc = 0.0f;
                    for (int col = 0; col < width; ++col) {
                        acc += matrix[row * width + col];
                    }
                    row_sums[row] = acc;
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": dedent(
            """
            #include <cmath>
            #include <iostream>
            #include <random>
            #include <sstream>
            #include <vector>

            static void verify_case(int width, int height, int threads_per_block, unsigned seed) {
                std::mt19937 rng(seed);
                std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

                const int n = width * height;
                std::vector<float> matrix(n);
                std::vector<float> sums(height, 0.0f);

                for (int i = 0; i < n; ++i) {
                    matrix[i] = dist(rng);
                }

                cuda_sim::launch_1d(row_sum, height, threads_per_block, matrix.data(), sums.data(), width, height);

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
            """
        ).strip()
        + "\n",
    },
    {
        "id": "cuda_launch_pipeline",
        "title": "cudaMalloc / cudaMemcpy / kernel launch",
        "difficulty": "基础",
        "summary": "第一次把 host 代码、显存分配、数据拷贝和 kernel launch 串成一条完整 CUDA 流水线。",
        "requires_cuda": True,
        "concepts": ["cudaMalloc", "cudaMemcpy", "kernel launch", "cudaFree"],
        "lesson_html": dedent(
            """
            <p>前面的题目里，你主要在写 kernel 本身。现在开始学一段真实 CUDA 程序在 host 侧通常会做什么。</p>
            <p>最常见的完整流程有 5 步：</p>
            <ol>
              <li>在 CPU 上准备数据</li>
              <li>用 <code>cudaMalloc</code> 在 GPU 上申请显存</li>
              <li>用 <code>cudaMemcpy</code> 把数据从 host 拷到 device</li>
              <li>用 <code>&lt;&lt;&lt;blocks, threads&gt;&gt;&gt;</code> 启动 kernel</li>
              <li>把结果从 device 拷回 host，并释放显存</li>
            </ol>
            <p>如果把 CPU 内存和 GPU 内存想成两个仓库，那么 <code>cudaMemcpy</code> 就像搬运车，<code>cudaMalloc</code> 是在 GPU 仓库里先租一块地方，kernel launch 则是“正式派工开工”。</p>
            <p>这题里你会同时写两部分：</p>
            <ul>
              <li>一个很简单的 kernel：把输入平方</li>
              <li>一个 host 函数：负责分配显存、拷贝、启动 kernel、取回结果、释放显存</li>
            </ul>
            <p>第一次写完整 CUDA 流水线时，不要怕代码看起来长。真正要记住的核心顺序只有一句：<strong>分配 -> 拷入 -> 启动 -> 拷回 -> 释放</strong>。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全下面两部分：</p>
            <ol>
              <li>kernel 里的平方计算：<code>out[idx] = in[idx] * in[idx]</code></li>
              <li>host 端的完整 CUDA 调用链：<code>cudaMalloc</code>、<code>cudaMemcpy</code>、kernel launch、<code>cudaDeviceSynchronize</code>、<code>cudaFree</code></li>
            </ol>
            <p>如果你写对了，输入数组里的每个数都会在 GPU 上被平方，然后结果回到 CPU 侧的 <code>host_out</code> 里。</p>
            """
        ).strip(),
        "hints": [
            "`host_in` 和 `host_out` 在 CPU 上，`d_in` 和 `d_out` 在 GPU 上。",
            "从 host 拷到 device 用 `cudaMemcpyHostToDevice`，反过来用 `cudaMemcpyDeviceToHost`。",
            "kernel launch 的 block 数通常写成 `(n + threads_per_block - 1) / threads_per_block`。",
        ],
        "starter_code": dedent(
            """
            __global__ void square_kernel(const float* in, float* out, int n) {
                int idx = 0;  // TODO: 计算全局线程索引
                if (idx < n) {
                    out[idx] = 0.0f;  // TODO: 改成 in[idx] * in[idx]
                }
            }

            void run_square_pipeline(const std::vector<float>& host_in, std::vector<float>& host_out) {
                int n = static_cast<int>(host_in.size());
                float* d_in = nullptr;
                float* d_out = nullptr;

                // TODO: 为 d_in 和 d_out 分配 GPU 显存

                // TODO: 把 host_in 拷到 d_in

                int threads_per_block = 128;
                int blocks = 0;  // TODO: 计算需要多少个 block

                // TODO: 启动 square_kernel

                // TODO: 等待 GPU 执行完成

                // TODO: 把 d_out 拷回 host_out

                // TODO: 释放 d_in 和 d_out
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void square_kernel(const float* in, float* out, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    out[idx] = in[idx] * in[idx];
                }
            }

            void run_square_pipeline(const std::vector<float>& host_in, std::vector<float>& host_out) {
                int n = static_cast<int>(host_in.size());
                float* d_in = nullptr;
                float* d_out = nullptr;

                CHECK_CUDA(cudaMalloc(&d_in, sizeof(float) * n));
                CHECK_CUDA(cudaMalloc(&d_out, sizeof(float) * n));

                CHECK_CUDA(cudaMemcpy(d_in, host_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

                int threads_per_block = 128;
                int blocks = (n + threads_per_block - 1) / threads_per_block;

                square_kernel<<<blocks, threads_per_block>>>(d_in, d_out, n);
                CHECK_CUDA(cudaDeviceSynchronize());

                CHECK_CUDA(cudaMemcpy(host_out.data(), d_out, sizeof(float) * n, cudaMemcpyDeviceToHost));

                CHECK_CUDA(cudaFree(d_in));
                CHECK_CUDA(cudaFree(d_out));
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "shared_block_reverse",
        "title": "shared memory 入门",
        "difficulty": "进阶",
        "summary": "先学会把一个 block 的数据搬进 shared memory，再在 block 内部做重排。",
        "requires_cuda": True,
        "concepts": ["__shared__", "__syncthreads()", "block 内协作", "局部重排"],
        "lesson_html": dedent(
            """
            <p><code>shared memory</code> 可以理解成“同一个 block 内所有线程共享的小黑板”。</p>
            <p>和全局显存比起来，它的特点是：</p>
            <ul>
              <li>访问更快</li>
              <li>只能被同一个 block 里的线程共同使用</li>
              <li>通常要配合 <code>__syncthreads()</code>，确保大家都写完再一起读</li>
            </ul>
            <p>这题里我们做一个很直观的练习：每个 block 先把自己的数据块搬进 shared memory，再把这一块里的顺序反过来写回全局内存。</p>
            <p>例如某个 block 里原本是：</p>
            <pre><code>[10, 20, 30, 40]</code></pre>
            <p>那么这个 block 写回后就变成：</p>
            <pre><code>[40, 30, 20, 10]</code></pre>
            <p>这题的重点不是“为什么一定要反转”，而是让你真正练一遍 shared memory 的固定套路：</p>
            <ol>
              <li>每个线程把自己的元素写进 <code>tile[threadIdx.x]</code></li>
              <li>调用 <code>__syncthreads()</code></li>
              <li>再从 shared memory 的另一个位置读出来</li>
            </ol>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全 kernel，让每个 block 单独完成“块内反转”。</p>
            <p>建议步骤：</p>
            <ol>
              <li>先把 <code>in[global]</code> 写进 <code>tile[local]</code></li>
              <li>同步一次</li>
              <li>计算当前线程要读取的反转位置：<code>blockDim.x - 1 - local</code></li>
              <li>把 shared memory 中反转后的值写回 <code>out[global]</code></li>
            </ol>
            """
        ).strip(),
        "hints": [
            "`local` 就是 `threadIdx.x`，表示线程在 block 内的位置。",
            "如果不写 `__syncthreads()`，有些线程可能会在别人还没写完时就开始读。",
            "这题只测试整块完整数据，所以你可以专注理解 shared memory 协作本身。",
        ],
        "starter_code": dedent(
            """
            __global__ void block_reverse(const int* in, int* out, int n) {
                __shared__ int tile[128];

                int local = threadIdx.x;
                int global = blockIdx.x * blockDim.x + threadIdx.x;

                if (global < n) {
                    tile[local] = 0;  // TODO: 改成从全局内存读入
                }
                __syncthreads();

                int reversed_local = 0;  // TODO: block 内反转位置
                if (global < n) {
                    out[global] = 0;  // TODO: 改成从 shared memory 读出反转后的值
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void block_reverse(const int* in, int* out, int n) {
                __shared__ int tile[128];

                int local = threadIdx.x;
                int global = blockIdx.x * blockDim.x + threadIdx.x;

                if (global < n) {
                    tile[local] = in[global];
                }
                __syncthreads();

                int reversed_local = blockDim.x - 1 - local;
                if (global < n) {
                    out[global] = tile[reversed_local];
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "parallel_reduction",
        "title": "shared memory 并行 reduction",
        "difficulty": "进阶",
        "summary": "第一次写真正的并行 reduction：每个 block 在 shared memory 中归约成一个 partial sum。",
        "requires_cuda": True,
        "concepts": ["__shared__", "tree reduction", "partial sums", "host + device 协同"],
        "lesson_html": dedent(
            """
            <p>这题开始进入 CUDA 里非常经典的一类问题：<strong>并行 reduction</strong>。</p>
            <p>目标很简单，就是把很多数加成一个总和。但真正的难点在于：很多线程要一起合作，还不能重复加、漏加、或者在别人没准备好时就抢先读数据。</p>
            <p>最经典的 block 内 reduction 写法通常长这样：</p>
            <ol>
              <li>每个线程先从全局内存取 1 个或 2 个值，先做一次局部和</li>
              <li>把局部和放进 shared memory</li>
              <li>用一个“对半缩小”的循环做 tree reduction</li>
              <li>最后 block 里的线程 0 写出这个 block 的 partial sum</li>
            </ol>
            <p>因为一个 block 只能处理自己这一小段数据，所以如果数组很大，最后会得到很多个 partial sums。这些 partial sums 还需要再合起来。</p>
            <p>为了让你把重点放在 reduction 本身，这题采取一种很常见也很好懂的结构：</p>
            <ul>
              <li>GPU kernel 负责把每个 block 归约成一个 partial sum</li>
              <li>host 端把 partial sums 拷回来，再做最后一次小规模累加</li>
            </ul>
            <p>这已经是真正的并行 reduction 了，只是最后一步留在 CPU 上，教学上更容易看清楚每一层在干什么。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全两部分：</p>
            <ol>
              <li>kernel 里的 shared memory reduction</li>
              <li>host 端的显存分配、kernel launch、partial sums 回传和最终累加</li>
            </ol>
            <p>这题的核心目标是：给你一个很长的 <code>host_in</code>，最后返回一个正确的总和。</p>
            """
        ).strip(),
        "hints": [
            "每个线程可以先读两个元素：`idx` 和 `idx + blockDim.x`，这样吞吐更高也更经典。",
            "归约循环里，`stride` 每轮减半，`tid < stride` 的线程负责把右半边加到左半边。",
            "kernel 只输出每个 block 的 partial sum，最后总和在 host 上把这些 partial sums 再加一遍。",
        ],
        "starter_code": dedent(
            """
            __global__ void reduce_sum_kernel(const float* in, float* block_sums, int n) {
                __shared__ float sdata[256];

                int tid = threadIdx.x;
                int idx = blockIdx.x * blockDim.x * 2 + threadIdx.x;

                float sum = 0.0f;
                if (idx < n) {
                    sum += 0.0f;  // TODO: 加上第一个元素
                }
                if (idx + blockDim.x < n) {
                    sum += 0.0f;  // TODO: 加上第二个元素
                }

                sdata[tid] = sum;
                __syncthreads();

                for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        sdata[tid] += 0.0f;  // TODO: 加上配对线程的数据
                    }
                    __syncthreads();
                }

                if (tid == 0) {
                    block_sums[blockIdx.x] = sdata[0];
                }
            }

            float run_parallel_reduce(const std::vector<float>& host_in) {
                int n = static_cast<int>(host_in.size());
                int threads_per_block = 256;
                int blocks = (n + threads_per_block * 2 - 1) / (threads_per_block * 2);

                float* d_in = nullptr;
                float* d_block_sums = nullptr;
                std::vector<float> host_block_sums(blocks, 0.0f);

                // TODO: 为 d_in 和 d_block_sums 分配显存

                // TODO: 把 host_in 拷到 d_in

                // TODO: 启动 reduce_sum_kernel

                // TODO: 等待 GPU 完成，并把 partial sums 拷回 host_block_sums

                // TODO: 释放显存

                float total = 0.0f;
                for (float value : host_block_sums) {
                    total += 0.0f;  // TODO: 把 partial sums 累加成最终结果
                }
                return total;
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void reduce_sum_kernel(const float* in, float* block_sums, int n) {
                __shared__ float sdata[256];

                int tid = threadIdx.x;
                int idx = blockIdx.x * blockDim.x * 2 + threadIdx.x;

                float sum = 0.0f;
                if (idx < n) {
                    sum += in[idx];
                }
                if (idx + blockDim.x < n) {
                    sum += in[idx + blockDim.x];
                }

                sdata[tid] = sum;
                __syncthreads();

                for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        sdata[tid] += sdata[tid + stride];
                    }
                    __syncthreads();
                }

                if (tid == 0) {
                    block_sums[blockIdx.x] = sdata[0];
                }
            }

            float run_parallel_reduce(const std::vector<float>& host_in) {
                int n = static_cast<int>(host_in.size());
                int threads_per_block = 256;
                int blocks = (n + threads_per_block * 2 - 1) / (threads_per_block * 2);

                float* d_in = nullptr;
                float* d_block_sums = nullptr;
                std::vector<float> host_block_sums(blocks, 0.0f);

                CHECK_CUDA(cudaMalloc(&d_in, sizeof(float) * n));
                CHECK_CUDA(cudaMalloc(&d_block_sums, sizeof(float) * blocks));

                CHECK_CUDA(cudaMemcpy(d_in, host_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

                reduce_sum_kernel<<<blocks, threads_per_block>>>(d_in, d_block_sums, n);
                CHECK_CUDA(cudaDeviceSynchronize());

                CHECK_CUDA(cudaMemcpy(host_block_sums.data(), d_block_sums, sizeof(float) * blocks, cudaMemcpyDeviceToHost));

                CHECK_CUDA(cudaFree(d_in));
                CHECK_CUDA(cudaFree(d_block_sums));

                float total = 0.0f;
                for (float value : host_block_sums) {
                    total += value;
                }
                return total;
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "atomic_histogram",
        "title": "atomicAdd 与并行 histogram",
        "difficulty": "进阶",
        "summary": "学习很多线程同时更新同一批计数器时，为什么需要 atomicAdd。",
        "requires_cuda": True,
        "concepts": ["atomicAdd", "竞争条件", "histogram", "并发写入"],
        "lesson_html": dedent(
            """
            <p>前面的题目里，大多数线程都在写自己独占的位置，比如 <code>out[idx]</code>。这时不会互相打架。</p>
            <p>但 histogram 不一样。假设很多线程都看到值 <code>3</code>，它们就都会想把 <code>bins[3]</code> 加一。</p>
            <p>如果这时候你只写：</p>
            <pre><code>bins[value] += 1;</code></pre>
            <p>那么多个线程可能会同时读到旧值，再同时写回，最后有些加法会“丢失”。这就是典型的数据竞争。</p>
            <p><code>atomicAdd</code> 的意思可以先理解成：<strong>这次加一必须排队、不能同时乱来</strong>。</p>
            <p>所以 histogram 的核心写法通常是：</p>
            <pre><code>atomicAdd(&amp;bins[value], 1);</code></pre>
            <p>这题非常重要，因为它让你第一次接触“正确性优先于并行度”的情况。有些操作虽然慢一点，但如果不用原子操作，结果就会错。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全两部分：</p>
            <ol>
              <li>kernel：对每个输入值所在的 bin 执行一次 <code>atomicAdd</code></li>
              <li>host：分配显存、把输入拷到 GPU、把 bins 初始化为 0、启动 kernel、拷回结果</li>
            </ol>
            <p>如果写对了，<code>host_bins[i]</code> 就会等于输入里数字 <code>i</code> 出现的次数。</p>
            """
        ).strip(),
        "hints": [
            "每个线程先读一个输入值 `value = values[idx]`。",
            "真正要原子加的是 `bins[value]`，所以参数写成 `&bins[value]`。",
            "histogram 的输出数组在 kernel 运行前要先初始化成 0。",
        ],
        "starter_code": dedent(
            """
            __global__ void histogram_kernel(const int* values, int* bins, int n, int num_bins) {
                int idx = 0;  // TODO: 计算全局线程索引
                if (idx < n) {
                    int value = values[idx];
                    if (value >= 0 && value < num_bins) {
                        // TODO: 用 atomicAdd 更新对应 bin
                    }
                }
            }

            void run_histogram(const std::vector<int>& host_values, std::vector<int>& host_bins, int num_bins) {
                int n = static_cast<int>(host_values.size());
                int* d_values = nullptr;
                int* d_bins = nullptr;

                // TODO: 为 d_values 和 d_bins 分配显存
                // TODO: 把 host_values 拷到 d_values
                // TODO: 把全 0 的 host_bins 拷到 d_bins

                int threads_per_block = 128;
                int blocks = 0;  // TODO: 计算 block 数

                // TODO: 启动 histogram_kernel
                // TODO: 同步并把 d_bins 拷回 host_bins
                // TODO: 释放显存
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void histogram_kernel(const int* values, int* bins, int n, int num_bins) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    int value = values[idx];
                    if (value >= 0 && value < num_bins) {
                        atomicAdd(&bins[value], 1);
                    }
                }
            }

            void run_histogram(const std::vector<int>& host_values, std::vector<int>& host_bins, int num_bins) {
                int n = static_cast<int>(host_values.size());
                int* d_values = nullptr;
                int* d_bins = nullptr;

                CHECK_CUDA(cudaMalloc(&d_values, sizeof(int) * n));
                CHECK_CUDA(cudaMalloc(&d_bins, sizeof(int) * num_bins));
                CHECK_CUDA(cudaMemcpy(d_values, host_values.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_bins, host_bins.data(), sizeof(int) * num_bins, cudaMemcpyHostToDevice));

                int threads_per_block = 128;
                int blocks = (n + threads_per_block - 1) / threads_per_block;

                histogram_kernel<<<blocks, threads_per_block>>>(d_values, d_bins, n, num_bins);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(host_bins.data(), d_bins, sizeof(int) * num_bins, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaFree(d_values));
                CHECK_CUDA(cudaFree(d_bins));
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "tiled_matmul",
        "title": "shared memory tiled matrix multiply",
        "difficulty": "进阶",
        "summary": "学习最经典的 shared memory tiling 模式：把 A 和 B 的小块搬进片上缓存再做乘加。",
        "requires_cuda": True,
        "concepts": ["tiling", "__shared__", "矩阵乘法", "数据复用"],
        "lesson_html": dedent(
            """
            <p>矩阵乘法是 GPU 教学里的经典大题，因为它能很好地展示 shared memory 为什么重要。</p>
            <p>如果直接从全局内存反复读，很多值会被重复取很多次。更高效的思路是：</p>
            <ol>
              <li>一次只处理一个小 tile</li>
              <li>把 A 和 B 对应的小块搬进 shared memory</li>
              <li>让一个 block 里的线程重复使用这些小块里的值</li>
            </ol>
            <p>这就是所谓的 tiled matrix multiply。它的核心不是公式变了，而是“先缓存，再复用”。</p>
            <p>最终每个线程仍然只负责一个输出元素 <code>C[row, col]</code>，只是它不再傻傻地每次都去全局内存拿数据，而是先和同 block 的线程一起把一小块数据搬到 shared memory 里。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全一个 16x16 tile 的矩阵乘法 kernel。</p>
            <p>建议按这个顺序写：</p>
            <ol>
              <li>先算当前线程负责的 <code>row</code> 和 <code>col</code></li>
              <li>在 tile 循环里把 A、B 的子块搬进 <code>tileA</code> 和 <code>tileB</code></li>
              <li>同步后做一段长度为 16 的乘加</li>
              <li>循环处理所有 tile，最后把总和写到 <code>C[row, col]</code></li>
            </ol>
            """
        ).strip(),
        "hints": [
            "A 的读取坐标是 `row, tile * TILE + tx`，B 的读取坐标是 `tile * TILE + ty, col`。",
            "越界时不要读全局内存，直接往 shared memory 里写 0。",
            "每轮 tile 都要有两次 `__syncthreads()`：一次在加载后，一次在计算结束准备进入下一轮前。",
        ],
        "starter_code": dedent(
            """
            __global__ void tiled_matmul_kernel(const float* A, const float* B, float* C, int n) {
                __shared__ float tileA[16][16];
                __shared__ float tileB[16][16];

                int tx = threadIdx.x;
                int ty = threadIdx.y;
                int row = 0;  // TODO: 当前线程负责的行
                int col = 0;  // TODO: 当前线程负责的列
                float acc = 0.0f;

                for (int tile = 0; tile < (n + 15) / 16; ++tile) {
                    int a_col = 0;  // TODO
                    int b_row = 0;  // TODO

                    tileA[ty][tx] = 0.0f;
                    tileB[ty][tx] = 0.0f;

                    if (row < n && a_col < n) {
                        tileA[ty][tx] = 0.0f;  // TODO: 从 A 读取
                    }
                    if (b_row < n && col < n) {
                        tileB[ty][tx] = 0.0f;  // TODO: 从 B 读取
                    }
                    __syncthreads();

                    for (int k = 0; k < 16; ++k) {
                        acc += 0.0f;  // TODO: tileA 与 tileB 的乘加
                    }
                    __syncthreads();
                }

                if (row < n && col < n) {
                    C[row * n + col] = acc;
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void tiled_matmul_kernel(const float* A, const float* B, float* C, int n) {
                __shared__ float tileA[16][16];
                __shared__ float tileB[16][16];

                int tx = threadIdx.x;
                int ty = threadIdx.y;
                int row = blockIdx.y * blockDim.y + ty;
                int col = blockIdx.x * blockDim.x + tx;
                float acc = 0.0f;

                for (int tile = 0; tile < (n + 15) / 16; ++tile) {
                    int a_col = tile * 16 + tx;
                    int b_row = tile * 16 + ty;

                    tileA[ty][tx] = 0.0f;
                    tileB[ty][tx] = 0.0f;

                    if (row < n && a_col < n) {
                        tileA[ty][tx] = A[row * n + a_col];
                    }
                    if (b_row < n && col < n) {
                        tileB[ty][tx] = B[b_row * n + col];
                    }
                    __syncthreads();

                    for (int k = 0; k < 16; ++k) {
                        acc += tileA[ty][k] * tileB[k][tx];
                    }
                    __syncthreads();
                }

                if (row < n && col < n) {
                    C[row * n + col] = acc;
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "tiled_transpose",
        "title": "coalescing 与 tiled transpose",
        "difficulty": "进阶",
        "summary": "用 shared memory 做二维转置，理解为什么 transpose 是讲 coalescing 的经典例子。",
        "requires_cuda": True,
        "concepts": ["coalescing", "transpose", "__shared__", "2D block"],
        "lesson_html": dedent(
            """
            <p>“coalescing” 可以先粗略理解成：<strong>同一批线程访问尽量连续的全局内存地址</strong>。</p>
            <p>矩阵转置是讲 coalescing 的经典例子，因为直接写 transpose 往往会出现一种尴尬情况：读的时候连续，写的时候跨得很散，或者反过来。</p>
            <p>常见优化思路是：</p>
            <ol>
              <li>先让线程按连续方式把一个 tile 读进 shared memory</li>
              <li>同步一次</li>
              <li>再从 shared memory 中按转置后的方向写回全局内存</li>
            </ol>
            <p>这样做的重点不是“transpose 本身”，而是借这个操作体会 shared memory 怎样帮助我们把不友好的全局访问变得更整齐。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全一个 16x16 的 tiled transpose kernel，把输入矩阵 <code>in[height][width]</code> 转置到输出矩阵 <code>out[width][height]</code>。</p>
            <p>记住：</p>
            <ul>
              <li>读入时索引用原矩阵的 <code>row, col</code></li>
              <li>写出时索引要交换行列位置</li>
              <li>shared memory 里可以先按原方向存，再按转置方向取</li>
            </ul>
            """
        ).strip(),
        "hints": [
            "原矩阵元素位置是 `row * width + col`。",
            "转置后输出矩阵的宽度变成 `height`，所以写出索引是 `out_row * height + out_col`。",
            "第二阶段的 block 坐标要交换使用：输出的 row/col 不是简单复用输入的那一套。",
        ],
        "starter_code": dedent(
            """
            __global__ void transpose_tiled_kernel(const float* in, float* out, int width, int height) {
                __shared__ float tile[16][16];

                int tx = threadIdx.x;
                int ty = threadIdx.y;
                int col = 0;  // TODO: 输入矩阵列坐标
                int row = 0;  // TODO: 输入矩阵行坐标

                if (row < height && col < width) {
                    tile[ty][tx] = 0.0f;  // TODO: 从输入矩阵读入
                }
                __syncthreads();

                int out_col = 0;  // TODO: 输出矩阵列坐标
                int out_row = 0;  // TODO: 输出矩阵行坐标

                if (out_row < width && out_col < height) {
                    out[out_row * height + out_col] = 0.0f;  // TODO: 从 shared memory 按转置方向写出
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void transpose_tiled_kernel(const float* in, float* out, int width, int height) {
                __shared__ float tile[16][16];

                int tx = threadIdx.x;
                int ty = threadIdx.y;
                int col = blockIdx.x * blockDim.x + tx;
                int row = blockIdx.y * blockDim.y + ty;

                if (row < height && col < width) {
                    tile[ty][tx] = in[row * width + col];
                }
                __syncthreads();

                int out_col = blockIdx.y * blockDim.y + tx;
                int out_row = blockIdx.x * blockDim.x + ty;

                if (out_row < width && out_col < height) {
                    out[out_row * height + out_col] = tile[tx][ty];
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "padded_transpose",
        "title": "bank conflicts 与 padded shared memory",
        "difficulty": "进阶",
        "summary": "学习为什么很多 shared memory tile 会写成 `[16][17]`，以及这和 bank conflicts 有什么关系。",
        "requires_cuda": True,
        "concepts": ["bank conflicts", "__shared__", "padding", "transpose"],
        "lesson_html": dedent(
            """
            <p>shared memory 虽然快，但它不是“怎么访问都一样快”。如果很多线程在同一时刻打到同一个 bank，就会发生 <strong>bank conflict</strong>。</p>
            <p>对于初学者，你可以先把它理解成：shared memory 内部也分了很多小通道，如果太多线程同时挤进同一条通道，就会排队。</p>
            <p>在 transpose 这类题里，一个很经典的技巧是把 tile 从：</p>
            <pre><code>float tile[16][16];</code></pre>
            <p>改成：</p>
            <pre><code>float tile[16][17];</code></pre>
            <p>也就是第二维多加 1 个 padding。这样做不会改变逻辑结果，但会改变 shared memory 的布局，常常能显著减少 bank conflicts。</p>
            <p>这题的目的不是让你现在就精确计算每个 bank，而是先建立一个很重要的性能直觉：<strong>数据布局本身，也会影响速度</strong>。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全一个带 padding 的 tiled transpose kernel。</p>
            <p>它和前一题 transpose 很像，但 shared memory 改成了 <code>tile[16][17]</code>。你要完成的仍然是：</p>
            <ol>
              <li>按原矩阵方向读入 shared memory</li>
              <li>同步</li>
              <li>按转置方向从 shared memory 写回输出矩阵</li>
            </ol>
            <p>这题逻辑结果和普通 tiled transpose 一样，重点在于认识“padding 是为了更友好的 shared memory 访问”。</p>
            """
        ).strip(),
        "hints": [
            "原矩阵读入索引仍然是 `row * width + col`。",
            "输出矩阵写出索引仍然是 `out_row * height + out_col`。",
            "和上一题唯一重要的新点是：shared tile 的第二维是 `17`，不是 `16`。",
        ],
        "starter_code": dedent(
            """
            __global__ void padded_transpose_kernel(const float* in, float* out, int width, int height) {
                __shared__ float tile[16][17];

                int tx = threadIdx.x;
                int ty = threadIdx.y;
                int col = 0;  // TODO: 输入矩阵列坐标
                int row = 0;  // TODO: 输入矩阵行坐标

                if (row < height && col < width) {
                    tile[ty][tx] = 0.0f;  // TODO: 从输入矩阵读入
                }
                __syncthreads();

                int out_col = 0;  // TODO: 输出矩阵列坐标
                int out_row = 0;  // TODO: 输出矩阵行坐标

                if (out_row < width && out_col < height) {
                    out[out_row * height + out_col] = 0.0f;  // TODO: 从 shared memory 按转置方向写出
                }
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void padded_transpose_kernel(const float* in, float* out, int width, int height) {
                __shared__ float tile[16][17];

                int tx = threadIdx.x;
                int ty = threadIdx.y;
                int col = blockIdx.x * blockDim.x + tx;
                int row = blockIdx.y * blockDim.y + ty;

                if (row < height && col < width) {
                    tile[ty][tx] = in[row * width + col];
                }
                __syncthreads();

                int out_col = blockIdx.y * blockDim.y + tx;
                int out_row = blockIdx.x * blockDim.x + ty;

                if (out_row < width && out_col < height) {
                    out[out_row * height + out_col] = tile[tx][ty];
                }
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "warp_shuffle_reduce",
        "title": "warp shuffle block-level 混合 reduction",
        "difficulty": "进阶",
        "summary": "先在 warp 内用 shuffle 归约，再让一个 warp 汇总整个 block 的结果。",
        "requires_cuda": True,
        "concepts": ["warp", "__shfl_down_sync", "block-level reduction", "lane", "shared memory"],
        "lesson_html": dedent(
            """
            <p>前面你已经做过 shared memory reduction。现在我们往前走一步：把 <strong>warp shuffle</strong> 和 <strong>shared memory</strong> 结合起来，做一个更现代的 block-level reduction。</p>
            <p>核心思路分两层：</p>
            <ol>
              <li>每个 warp 先用 <code>__shfl_down_sync</code> 在寄存器里完成自己的局部归约</li>
              <li>每个 warp 的 lane 0 把结果写到 shared memory，再由第 0 个 warp 做最后一次归约</li>
            </ol>
            <p>warp 内最常见的模式还是这段：</p>
            <pre><code>for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
}</code></pre>
            <p>它的直觉可以先理解成：lane 0 不断把右边 lane 的值吸过来，offset 一轮轮减半，最后 lane 0 拿到整个 warp 的总和。</p>
            <p>然后再把“每个 warp 的结果”凑到一起，这样就得到了整个 block 的 partial sum。</p>
            <p>这题的目标是建立层次感：<strong>warp 内用 shuffle，warp 之间再借一点 shared memory 做汇总</strong>。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全一个 block-level 混合 reduction。</p>
            <p>你需要完成三件事：</p>
            <ol>
              <li>用 <code>__shfl_down_sync</code> 写 warp 内归约循环</li>
              <li>只让每个 warp 的 <code>lane == 0</code> 把局部和写到 shared memory</li>
              <li>再让第 0 个 warp 把这些 warp sums 归约成整个 block 的结果</li>
            </ol>
            """
        ).strip(),
        "hints": [
            "`lane` 就是 `threadIdx.x % warpSize`。",
            "`warp_id` 可以用 `threadIdx.x / warpSize` 算出来。",
            "第 0 个 warp 做第二轮归约时，只让 `lane < num_warps_in_block` 的线程去读 `warp_sums[lane]`。",
        ],
        "starter_code": dedent(
            """
            __device__ float warp_reduce_sum(float value) {
                for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
                    value += 0.0f;  // TODO: 用 __shfl_down_sync 取相邻 lane 的值并相加
                }
                return value;
            }

            __global__ void block_shuffle_reduce_kernel(const float* in, float* block_sums, int n) {
                __shared__ float warp_sums[8];

                int tid = threadIdx.x;
                int lane = tid % warpSize;
                int warp_id = tid / warpSize;
                int idx = blockIdx.x * blockDim.x * 2 + tid;

                float value = 0.0f;
                if (idx < n) {
                    value += in[idx];
                }
                if (idx + blockDim.x < n) {
                    value += in[idx + blockDim.x];
                }

                value = warp_reduce_sum(value);

                if (lane == 0) {
                    warp_sums[warp_id] = 0.0f;  // TODO: 写入这个 warp 的局部和
                }
                __syncthreads();

                if (warp_id == 0) {
                    int num_warps = blockDim.x / warpSize;
                    float block_value = 0.0f;
                    if (lane < num_warps) {
                        block_value = 0.0f;  // TODO: 读出 warp_sums[lane]
                    }
                    block_value = warp_reduce_sum(block_value);
                    if (lane == 0) {
                        block_sums[blockIdx.x] = 0.0f;  // TODO: 写出整个 block 的总和
                    }
                }
            }

            float run_block_shuffle_reduce(const std::vector<float>& host_in) {
                int n = static_cast<int>(host_in.size());
                int threads_per_block = 256;
                int blocks = (n + threads_per_block * 2 - 1) / (threads_per_block * 2);

                float* d_in = nullptr;
                float* d_block_sums = nullptr;
                std::vector<float> host_block_sums(blocks, 0.0f);

                // TODO: 分配显存并拷贝输入
                // TODO: 启动 block_shuffle_reduce_kernel
                // TODO: 把 block sums 拷回 host，再释放显存

                float total = 0.0f;
                for (float value : host_block_sums) {
                    total += 0.0f;  // TODO: 把每个 block 的 partial sum 加起来
                }
                return total;
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __device__ float warp_reduce_sum(float value) {
                for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
                    value += __shfl_down_sync(0xffffffff, value, offset);
                }
                return value;
            }

            __global__ void block_shuffle_reduce_kernel(const float* in, float* block_sums, int n) {
                __shared__ float warp_sums[8];

                int tid = threadIdx.x;
                int lane = tid % warpSize;
                int warp_id = tid / warpSize;
                int idx = blockIdx.x * blockDim.x * 2 + tid;

                float value = 0.0f;
                if (idx < n) {
                    value += in[idx];
                }
                if (idx + blockDim.x < n) {
                    value += in[idx + blockDim.x];
                }

                value = warp_reduce_sum(value);

                if (lane == 0) {
                    warp_sums[warp_id] = value;
                }
                __syncthreads();

                if (warp_id == 0) {
                    int num_warps = blockDim.x / warpSize;
                    float block_value = 0.0f;
                    if (lane < num_warps) {
                        block_value = warp_sums[lane];
                    }
                    block_value = warp_reduce_sum(block_value);
                    if (lane == 0) {
                        block_sums[blockIdx.x] = block_value;
                    }
                }
            }

            float run_block_shuffle_reduce(const std::vector<float>& host_in) {
                int n = static_cast<int>(host_in.size());
                int threads_per_block = 256;
                int blocks = (n + threads_per_block * 2 - 1) / (threads_per_block * 2);

                float* d_in = nullptr;
                float* d_block_sums = nullptr;
                std::vector<float> host_block_sums(blocks, 0.0f);

                CHECK_CUDA(cudaMalloc(&d_in, sizeof(float) * n));
                CHECK_CUDA(cudaMalloc(&d_block_sums, sizeof(float) * blocks));
                CHECK_CUDA(cudaMemcpy(d_in, host_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice));

                block_shuffle_reduce_kernel<<<blocks, threads_per_block>>>(d_in, d_block_sums, n);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(host_block_sums.data(), d_block_sums, sizeof(float) * blocks, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaFree(d_in));
                CHECK_CUDA(cudaFree(d_block_sums));

                float total = 0.0f;
                for (float value : host_block_sums) {
                    total += value;
                }
                return total;
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
    {
        "id": "cuda_event_benchmark",
        "title": "cudaEvent 性能对比实验",
        "difficulty": "进阶",
        "summary": "学习用 `cudaEvent` 给两个 kernel 计时，并自动输出 naive / optimized 的速度对比。",
        "requires_cuda": True,
        "concepts": ["cudaEvent_t", "cudaEventRecord", "cudaEventElapsedTime", "benchmark"],
        "lesson_html": dedent(
            """
            <p>学 CUDA 到这个阶段，已经不只是“能不能跑对”，还要开始学“怎么做一个最基础的性能实验”。</p>
            <p>CUDA 里最常见的计时工具之一就是 <code>cudaEvent</code>：</p>
            <ol>
              <li>创建 start / stop 两个 event</li>
              <li>在 kernel 前后分别 record</li>
              <li>synchronize 等待 stop 完成</li>
              <li>用 <code>cudaEventElapsedTime</code> 计算毫秒数</li>
            </ol>
            <p>这题里我们给你两个都能正确工作的 kernel：</p>
            <ul>
              <li>一个 naive 的单元素写法</li>
              <li>一个 grid-stride 的写法</li>
            </ul>
            <p>你的任务不是重新设计算法，而是把 host 侧 benchmark 流程补完整，让程序能测出两者的运行时间，并确认输出结果正确。</p>
            <p>这类题的价值在于：你会第一次接触 <strong>“写程序 + 做实验 + 解释结果”</strong> 这整套 GPU 开发习惯。</p>
            """
        ).strip(),
        "task_html": dedent(
            """
            <p>请补全 host 侧 benchmark 代码，完成下面几件事：</p>
            <ol>
              <li>创建 `cudaEvent_t`</li>
              <li>分别给两个 kernel 计时</li>
              <li>把其中一个结果拷回 host 用于 correctness check</li>
              <li>释放 event 和显存</li>
            </ol>
            <p>最终返回的结构体里要有两个字段：<code>naive_ms</code> 和 <code>optimized_ms</code>。页面会自动把它们显示成速度对比面板。</p>
            """
        ).strip(),
        "hints": [
            "典型顺序是 `cudaEventCreate -> cudaEventRecord(start) -> kernel -> cudaEventRecord(stop) -> cudaEventSynchronize(stop) -> cudaEventElapsedTime`。",
            "为了让时间更稳定，可以在每个 kernel 外面包一个小循环重复多次。",
            "计时只是实验的一部分，别忘了最后仍然要检查输出数组是不是对的。",
        ],
        "starter_code": dedent(
            """
            __global__ void naive_scale_kernel(const float* in, float* out, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    out[idx] = in[idx] * 2.0f;
                }
            }

            __global__ void stride_scale_kernel(const float* in, float* out, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                int stride = blockDim.x * gridDim.x;
                for (int i = idx; i < n; i += stride) {
                    out[i] = in[i] * 2.0f;
                }
            }

            struct BenchmarkResult {
                float naive_ms;
                float optimized_ms;
            };

            BenchmarkResult benchmark_scale_kernels(const std::vector<float>& host_in, std::vector<float>& host_out) {
                int n = static_cast<int>(host_in.size());
                float* d_in = nullptr;
                float* d_out = nullptr;
                cudaEvent_t start;
                cudaEvent_t stop;

                // TODO: 分配显存并拷贝输入
                // TODO: 创建 start / stop event

                int threads_per_block = 256;
                int blocks = (n + threads_per_block - 1) / threads_per_block;
                int repeat = 50;

                float naive_ms = 0.0f;
                float optimized_ms = 0.0f;

                // TODO: 给 naive_scale_kernel 计时
                // TODO: 给 stride_scale_kernel 计时
                // TODO: 把结果拷回 host_out
                // TODO: 销毁 event 和释放显存

                return {naive_ms, optimized_ms};
            }
            """
        ).strip()
        + "\n",
        "solution_code": dedent(
            """
            __global__ void naive_scale_kernel(const float* in, float* out, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n) {
                    out[idx] = in[idx] * 2.0f;
                }
            }

            __global__ void stride_scale_kernel(const float* in, float* out, int n) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                int stride = blockDim.x * gridDim.x;
                for (int i = idx; i < n; i += stride) {
                    out[i] = in[i] * 2.0f;
                }
            }

            struct BenchmarkResult {
                float naive_ms;
                float optimized_ms;
            };

            BenchmarkResult benchmark_scale_kernels(const std::vector<float>& host_in, std::vector<float>& host_out) {
                int n = static_cast<int>(host_in.size());
                float* d_in = nullptr;
                float* d_out = nullptr;
                cudaEvent_t start;
                cudaEvent_t stop;

                CHECK_CUDA(cudaMalloc(&d_in, sizeof(float) * n));
                CHECK_CUDA(cudaMalloc(&d_out, sizeof(float) * n));
                CHECK_CUDA(cudaMemcpy(d_in, host_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaEventCreate(&start));
                CHECK_CUDA(cudaEventCreate(&stop));

                int threads_per_block = 256;
                int blocks = (n + threads_per_block - 1) / threads_per_block;
                int repeat = 50;

                float naive_ms = 0.0f;
                float optimized_ms = 0.0f;

                CHECK_CUDA(cudaEventRecord(start));
                for (int iter = 0; iter < repeat; ++iter) {
                    naive_scale_kernel<<<blocks, threads_per_block>>>(d_in, d_out, n);
                }
                CHECK_CUDA(cudaEventRecord(stop));
                CHECK_CUDA(cudaEventSynchronize(stop));
                CHECK_CUDA(cudaEventElapsedTime(&naive_ms, start, stop));

                CHECK_CUDA(cudaEventRecord(start));
                for (int iter = 0; iter < repeat; ++iter) {
                    stride_scale_kernel<<<blocks, threads_per_block>>>(d_in, d_out, n);
                }
                CHECK_CUDA(cudaEventRecord(stop));
                CHECK_CUDA(cudaEventSynchronize(stop));
                CHECK_CUDA(cudaEventElapsedTime(&optimized_ms, start, stop));

                CHECK_CUDA(cudaMemcpy(host_out.data(), d_out, sizeof(float) * n, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaEventDestroy(start));
                CHECK_CUDA(cudaEventDestroy(stop));
                CHECK_CUDA(cudaFree(d_in));
                CHECK_CUDA(cudaFree(d_out));

                return {naive_ms, optimized_ms};
            }
            """
        ).strip()
        + "\n",
        "harness_code": "int main() { return 0; }\n",
    },
]

DIAGRAMS_BY_ID = {
    "indexing_1d": {
        "title": "线程怎么找到自己的数组位置",
        "intro": "把线程想成小工人。每个线程先算出自己的 idx，然后只处理那个位置。",
        "lanes": [
            {
                "label": "Block 0",
                "items": [
                    {"label": "t0", "note": "idx = 0"},
                    {"label": "t1", "note": "idx = 1"},
                    {"label": "t2", "note": "idx = 2"},
                    {"label": "t3", "note": "idx = 3"},
                ],
            },
            {
                "label": "Block 1",
                "items": [
                    {"label": "t0", "note": "idx = 4"},
                    {"label": "t1", "note": "idx = 5"},
                    {"label": "t2", "note": "idx = 6"},
                    {"label": "t3", "note": "idx = 7"},
                ],
            },
        ],
        "footer": "先看 block 在第几组，再看 thread 在组内第几个，最后两者拼起来得到全局 idx。",
    },
    "vector_add": {
        "title": "一个线程处理一个元素",
        "intro": "这题和上一题的 idx 完全一样，只是每个线程这次要做一次加法。",
        "lanes": [
            {
                "label": "线程到数据的映射",
                "items": [
                    {"label": "idx 0", "note": "c[0] = a[0] + b[0]"},
                    {"label": "idx 1", "note": "c[1] = a[1] + b[1]"},
                    {"label": "idx 2", "note": "c[2] = a[2] + b[2]"},
                    {"label": "idx 3", "note": "c[3] = a[3] + b[3]"},
                ],
            }
        ],
        "footer": "重点不是把整条数组算完，而是当前线程只负责自己的那个 idx。",
    },
    "saxpy": {
        "title": "同一个位置，先乘再加，再写回",
        "intro": "每个线程还是只管一个 idx，只是这次计算式变成 alpha * x[idx] + y[idx]。",
        "lanes": [
            {
                "label": "单个线程在做什么",
                "items": [
                    {"label": "读 x[idx]", "note": "取当前输入值"},
                    {"label": "读 y[idx]", "note": "取当前位置旧值"},
                    {"label": "乘 alpha", "note": "alpha * x[idx]"},
                    {"label": "写回 y[idx]", "note": "更新结果"},
                ],
            }
        ],
        "footer": "如果你能把这题和 vector_add 联系起来，就说明你已经在适应 kernel 参数和原地更新了。",
    },
    "matrix_add_2d": {
        "title": "二维线程坐标到矩阵坐标",
        "intro": "这次线程不只知道自己在 x 方向的位置，还要知道自己在 y 方向的位置。",
        "lanes": [
            {
                "label": "Block (0, 0)",
                "items": [
                    {"label": "(tx=0, ty=0)", "note": "(row=0, col=0)"},
                    {"label": "(tx=1, ty=0)", "note": "(row=0, col=1)"},
                    {"label": "(tx=0, ty=1)", "note": "(row=1, col=0)"},
                    {"label": "(tx=1, ty=1)", "note": "(row=1, col=1)"},
                ],
            },
            {
                "label": "压平成一维",
                "items": [
                    {"label": "(0, 0)", "note": "idx = 0 * width + 0"},
                    {"label": "(0, 1)", "note": "idx = 0 * width + 1"},
                    {"label": "(1, 0)", "note": "idx = 1 * width + 0"},
                    {"label": "(1, 1)", "note": "idx = 1 * width + 1"},
                ],
            },
        ],
        "footer": "二维题最容易错的是 row/col 写反。先分清行和列，再写 row * width + col。",
    },
    "grid_stride_loop": {
        "title": "同一个线程要跳着处理多个位置",
        "intro": "如果总线程数不够覆盖所有元素，一个线程就要按固定步长反复干活。",
        "lanes": [
            {
                "label": "线程 0",
                "items": [
                    {"label": "i = 0", "note": "第一次处理"},
                    {"label": "i = 128", "note": "加一个 stride"},
                    {"label": "i = 256", "note": "再加一个 stride"},
                ],
            },
            {
                "label": "线程 1",
                "items": [
                    {"label": "i = 1", "note": "第一次处理"},
                    {"label": "i = 129", "note": "加一个 stride"},
                    {"label": "i = 257", "note": "再加一个 stride"},
                ],
            },
        ],
        "footer": "stride 就是整个 grid 里线程总数，所以每次跳过去后，刚好轮到自己下一轮该负责的位置。",
    },
    "row_sum": {
        "title": "一个线程负责一整行",
        "intro": "这题不是一个线程只管一个元素，而是一个线程把一整行从左加到右。",
        "lanes": [
            {
                "label": "线程 row = 0",
                "items": [
                    {"label": "col 0", "note": "acc += matrix[0 * width + 0]"},
                    {"label": "col 1", "note": "acc += matrix[0 * width + 1]"},
                    {"label": "col 2", "note": "继续累加"},
                    {"label": "写回", "note": "row_sums[0] = acc"},
                ],
            },
            {
                "label": "线程 row = 1",
                "items": [
                    {"label": "col 0", "note": "acc += matrix[1 * width + 0]"},
                    {"label": "col 1", "note": "acc += matrix[1 * width + 1]"},
                    {"label": "col 2", "note": "继续累加"},
                    {"label": "写回", "note": "row_sums[1] = acc"},
                ],
            },
        ],
        "footer": "这是理解 reduction 的第一步：先明白“把很多值累加成一个值”到底在代码里长什么样。",
    },
    "cuda_launch_pipeline": {
        "title": "完整 host-device 流水线",
        "intro": "这题第一次把 CPU 侧和 GPU 侧的工作连起来：分配、拷贝、launch、回传、释放。",
        "lanes": [
            {
                "label": "Host 侧顺序",
                "items": [
                    {"label": "cudaMalloc", "note": "先给 d_in / d_out 分配显存"},
                    {"label": "cudaMemcpy", "note": "把 host_in 搬到 d_in"},
                    {"label": "kernel launch", "note": "square_kernel<<<...>>>(...)"},
                    {"label": "cudaMemcpy", "note": "把 d_out 搬回 host_out"},
                ],
            },
            {
                "label": "Device 侧工作",
                "items": [
                    {"label": "thread 0", "note": "算 out[0] = in[0]^2"},
                    {"label": "thread 1", "note": "算 out[1] = in[1]^2"},
                    {"label": "thread 2", "note": "算 out[2] = in[2]^2"},
                    {"label": "更多线程", "note": "继续覆盖其余 idx"},
                ],
            },
        ],
        "footer": "第一次写 CUDA host 代码时，顺序比细节更重要：分配 -> 拷入 -> 启动 -> 拷回 -> 释放。",
    },
    "shared_block_reverse": {
        "title": "shared memory 像 block 内的小黑板",
        "intro": "每个线程先把自己的值写到 shared memory，再从反转位置把值读回来。",
        "lanes": [
            {
                "label": "写入阶段",
                "items": [
                    {"label": "thread 0", "note": "tile[0] = in[global0]"},
                    {"label": "thread 1", "note": "tile[1] = in[global1]"},
                    {"label": "thread 2", "note": "tile[2] = in[global2]"},
                    {"label": "thread 3", "note": "tile[3] = in[global3]"},
                ],
            },
            {
                "label": "同步后读取",
                "items": [
                    {"label": "thread 0", "note": "读 tile[last]"},
                    {"label": "thread 1", "note": "读 tile[last-1]"},
                    {"label": "thread 2", "note": "读 tile[last-2]"},
                    {"label": "thread 3", "note": "读 tile[last-3]"},
                ],
            },
        ],
        "footer": "如果没有 __syncthreads()，就可能有人还没写完，另一些线程已经开始读了。",
    },
    "parallel_reduction": {
        "title": "树形 reduction 怎么收缩",
        "intro": "每一轮 stride 都减半，把右半边的数据不断加到左半边。",
        "lanes": [
            {
                "label": "初始 shared memory",
                "items": [
                    {"label": "sdata[0]", "note": "线程 0 的局部和"},
                    {"label": "sdata[1]", "note": "线程 1 的局部和"},
                    {"label": "sdata[2]", "note": "线程 2 的局部和"},
                    {"label": "sdata[3]", "note": "线程 3 的局部和"},
                ],
            },
            {
                "label": "stride = 2",
                "items": [
                    {"label": "tid 0", "note": "加上 sdata[2]"},
                    {"label": "tid 1", "note": "加上 sdata[3]"},
                ],
            },
            {
                "label": "stride = 1",
                "items": [
                    {"label": "tid 0", "note": "再加上 sdata[1]"},
                    {"label": "结果", "note": "sdata[0] 变成整个 block 的总和"},
                ],
            },
        ],
        "footer": "block 内先归约成 partial sum，多个 block 的 partial sums 再由 host 端做最后一次合并。",
    },
    "atomic_histogram": {
        "title": "很多线程同时抢同一个 bin",
        "intro": "如果多个线程都要更新 bins[3] 这种同一个位置，就不能再用普通加法了。",
        "lanes": [
            {
                "label": "没有 atomicAdd 时",
                "items": [
                    {"label": "thread A", "note": "读到 bins[3] = 5"},
                    {"label": "thread B", "note": "也读到 bins[3] = 5"},
                    {"label": "A 写回 6", "note": "加一次成功"},
                    {"label": "B 也写回 6", "note": "一次更新被覆盖掉"},
                ],
            },
            {
                "label": "有 atomicAdd 时",
                "items": [
                    {"label": "thread A", "note": "排队加一"},
                    {"label": "thread B", "note": "等 A 完成再加一"},
                    {"label": "最终结果", "note": "5 -> 6 -> 7，不会丢失更新"},
                ],
            },
        ],
        "footer": "atomicAdd 的直觉可以先记成：同一个地址的更新必须排队，不能并发乱写。",
    },
    "tiled_matmul": {
        "title": "把矩阵乘法拆成很多小 tile",
        "intro": "每个 block 只负责一小块输出矩阵，并反复复用搬进 shared memory 的 A、B 子块。",
        "lanes": [
            {
                "label": "读取 tile",
                "items": [
                    {"label": "tileA", "note": "从 A 读一小块到 shared memory"},
                    {"label": "tileB", "note": "从 B 读一小块到 shared memory"},
                    {"label": "同步", "note": "确保整个 block 都写完了"},
                ],
            },
            {
                "label": "计算一个输出元素",
                "items": [
                    {"label": "线程 (row, col)", "note": "固定负责 C[row, col]"},
                    {"label": "k = 0..15", "note": "累加 tileA[ty][k] * tileB[k][tx]"},
                    {"label": "多轮 tile", "note": "处理完整条 K 维度"},
                ],
            },
        ],
        "footer": "tile 的价值在于数据复用：一块数据搬进 shared memory 后，会被同 block 的很多线程重复使用。",
    },
    "tiled_transpose": {
        "title": "先连续读，再转置写",
        "intro": "transpose 是 coalescing 经典案例：shared memory 可以帮你把访问方向转过来。",
        "lanes": [
            {
                "label": "读入阶段",
                "items": [
                    {"label": "thread x 连续变化", "note": "按一整行连续读入 tile[ty][tx]"},
                    {"label": "shared tile", "note": "先按原矩阵方向存起来"},
                ],
            },
            {
                "label": "写出阶段",
                "items": [
                    {"label": "读 tile[tx][ty]", "note": "从 shared memory 里交换行列"},
                    {"label": "写到 out", "note": "按转置后的坐标写回全局内存"},
                ],
            },
        ],
        "footer": "这题的重点不是只会写转置，而是体会 shared memory 怎么帮助我们整理全局访存模式。",
    },
    "padded_transpose": {
        "title": "tile 的第二维为什么多 1",
        "intro": "逻辑上还是 transpose，但 shared memory 从 [16][16] 变成 [16][17]，目的是改变布局、减少 bank conflicts。",
        "lanes": [
            {
                "label": "没有 padding：按列读取时容易挤到同一组 bank",
                "items": [
                    {"label": "lane 0 -> tile[0][0]", "note": "读第 0 行第 0 列"},
                    {"label": "lane 1 -> tile[1][0]", "note": "地址步长很规律，容易映射到同组 bank"},
                    {"label": "lane 2 -> tile[2][0]", "note": "还是在读同一列"},
                    {"label": "结果", "note": "很多线程在同一拍访问同一类 bank，产生冲突"},
                ],
            },
            {
                "label": "有 padding：tile[16][17] 把布局打散",
                "items": [
                    {"label": "lane 0 -> tile[0][0]", "note": "仍然读第 0 行第 0 列"},
                    {"label": "lane 1 -> tile[1][0]", "note": "但下一行起始地址不再和上面完全对齐"},
                    {"label": "lane 2 -> tile[2][0]", "note": "bank 分布被错开"},
                    {"label": "结果", "note": "逻辑结果不变，但访问更不容易撞车"},
                ],
            },
            {
                "label": "你现在先记住的结论",
                "items": [
                    {"label": "[16][16]", "note": "更容易在转置访问时遇到 bank conflicts"},
                    {"label": "[16][17]", "note": "常见技巧：多加一列 padding，减少冲突"},
                ],
            },
        ],
        "footer": "先不用死记 bank 编号。先记住这类经验法则：shared memory 里多加一列 padding，常常能让转置类访问更顺。",
    },
    "warp_shuffle_reduce": {
        "title": "先 warp 内归约，再 block 内汇总",
        "intro": "这一题不是只做一个 warp 的和，而是让每个 warp 先出一个结果，再让第 0 个 warp 汇总整个 block。",
        "lanes": [
            {
                "label": "第一层：warp 内 shuffle reduction",
                "items": [
                    {"label": "warp 0", "note": "lane 0 最后拿到 warp 0 的局部和"},
                    {"label": "warp 1", "note": "lane 0 最后拿到 warp 1 的局部和"},
                    {"label": "warp 2", "note": "每个 warp 都独立做同样的事"},
                ],
            },
            {
                "label": "第二层：lane 0 写 shared memory",
                "items": [
                    {"label": "warp_sums[0]", "note": "保存 warp 0 的结果"},
                    {"label": "warp_sums[1]", "note": "保存 warp 1 的结果"},
                    {"label": "warp_sums[2]", "note": "保存 warp 2 的结果"},
                    {"label": "更多 warp", "note": "继续写各自的局部和"},
                ],
            },
            {
                "label": "第三层：第 0 个 warp 汇总全 block",
                "items": [
                    {"label": "lane 0..7", "note": "分别读 warp_sums[0..7]"},
                    {"label": "再做一次 shuffle", "note": "第 0 个 warp 内部继续归约"},
                    {"label": "lane 0", "note": "最终写出整个 block 的 partial sum"},
                ],
            },
        ],
        "footer": "这题的层次是：warp 内用 shuffle，warp 之间借 shared memory 传递，再由第 0 个 warp 收尾。",
    },
    "cuda_event_benchmark": {
        "title": "最基础的 GPU 计时流程",
        "intro": "用 start / stop 两个 event 包住 kernel，就能开始做最基础的性能实验。",
        "lanes": [
            {
                "label": "计时顺序",
                "items": [
                    {"label": "EventCreate", "note": "先准备 start 和 stop"},
                    {"label": "Record(start)", "note": "kernel 前打点"},
                    {"label": "Record(stop)", "note": "kernel 后打点"},
                    {"label": "ElapsedTime", "note": "计算毫秒数"},
                ],
            },
            {
                "label": "实验习惯",
                "items": [
                    {"label": "重复多次", "note": "避免一次测量太抖"},
                    {"label": "先看 correctness", "note": "结果不对时，计时没有意义"},
                ],
            },
        ],
        "footer": "这类 benchmark 题的重点是建立实验习惯：会计时、会对比、也会先确认输出正确。",
    },
}

REMOVED_EXERCISE_IDS = {"tiled_transpose"}

LESSON_ORDER = [
    "indexing_1d",
    "vector_add",
    "saxpy",
    "matrix_add_2d",
    "cuda_launch_pipeline",
    "grid_stride_loop",
    "row_sum",
    "shared_block_reverse",
    "parallel_reduction",
    "atomic_histogram",
    "tiled_matmul",
    "padded_transpose",
    "warp_shuffle_reduce",
    "cuda_event_benchmark",
]

DIFFICULTY_OVERRIDES = {
    "grid_stride_loop": "基础",
    "row_sum": "进阶",
    "cuda_event_benchmark": "进阶",
}

exercise_map = {exercise["id"]: exercise for exercise in EXERCISES if exercise["id"] not in REMOVED_EXERCISE_IDS}
EXERCISES = [exercise_map[exercise_id] for exercise_id in LESSON_ORDER]

for exercise in EXERCISES:
    if exercise["id"] in DIFFICULTY_OVERRIDES:
        exercise["difficulty"] = DIFFICULTY_OVERRIDES[exercise["id"]]
    exercise["diagram"] = DIAGRAMS_BY_ID[exercise["id"]]

EXERCISE_BY_ID = {exercise["id"]: exercise for exercise in EXERCISES}
