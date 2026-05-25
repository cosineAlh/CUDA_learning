# CUDA Learning Playground

这是一个本地可运行的 CUDA 教学小工具，优先使用真实 CUDA 工具链来练核心概念：

- 1D 线程索引
- 向量加法
- SAXPY
- 2D 矩阵加法
- Grid-stride loop
- 行归约基础
- cudaMalloc / cudaMemcpy / kernel launch
- shared memory 入门
- shared memory 并行 reduction
- atomicAdd 与并行 histogram
- shared memory tiled matrix multiply
- coalescing 与 tiled transpose
- bank conflicts 与 padded shared memory
- warp shuffle reduction
- cudaEvent 性能对比实验
- 手写 kernel
- 点击运行后自动验证 testcase
- 本地记录通过进度
- 一键查看参考答案
- 真实 `nvcc` 编译与 GPU 运行

## 启动

```bash
python3 run.py serve
```

然后打开浏览器访问：

```text
http://127.0.0.1:8765
```

## 自测

```bash
python3 run.py smoke-test
```

## 目录说明

- `run.py`: 启动本地服务和命令行入口
- `engine.py`: 保存代码、编译提交、运行 testcase
- `course_data.py`: 课程内容、starter code、参考答案、测试逻辑
- `include/cuda_emulator.hpp`: 没有 `nvcc` 时使用的回退模拟器
- `web/`: 本地网页界面
- `workspace/`: 你的练习代码会自动保存在这里

## 运行方式

- 默认优先使用 `nvcc` 编译，并在真实 GPU 上运行 testcase
- 如果将来换到没有 `nvcc` 的环境，工具会自动回退到本地模拟器模式
- 当前题目仍然以入门 kernel、索引和基础并行为主
