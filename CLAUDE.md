# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目简介

LEAP-VO (Long-term Effective Any Point Tracking for Visual Odometry) 是 CVPR 2024 论文的官方实现。通过**长时序任意点跟踪**实现视觉里程计，包含运动估计、遮挡处理和轨迹概率建模。

## 环境配置

### 硬件要求
- CUDA 11.3，NVIDIA GPU（官方测试于 RTX A4000，本环境为 8 GPU）
- Ubuntu 20.04+，PyTorch 1.12.0

### 激活环境

```bash
source activate_env.sh
```

此脚本会：
1. 设置 `CUDA_HOME=/usr/local/cuda-11.3`
2. 激活 conda 环境 `tjc-leapvo`
3. 打印 PyTorch 和 CUDA 版本确认环境就绪

环境已包含全部依赖（`torch-scatter`、`hydra-core`、`open3d`、`evo` 等），无需额外安装。

### 编译 CUDA 扩展

如果需要重新编译 C++/CUDA 扩展：

```bash
pip install -e .
```

编译产物已在 `build/` 目录下，通常无需重新编译。两个 CUDA 扩展模块：
- `cuda_corr`：高效相关计算（`main/backend/altcorr/`）
- `lietorch_backends`：李代数 SE3 运算（`main/backend/lietorch/`，依赖 `thirdparty/eigen-3.4.0`）

## 运行 Demo

```bash
source activate_env.sh
python main/eval.py \
  --config-path=../configs \
  --config-name=demo \
  data.imagedir=data/samples/sintel_market_5/frames \
  data.calib=data/samples/sintel_market_5/calib.txt \
  data.savedir=logs/sintel_market_5 \
  data.name=sintel_market_5 \
  save_trajectory=true \
  save_video=true \
  save_plot=true
```

输出文件在 `logs/{data.savedir}/{data.name}/` 下：
- `leapvo_traj.txt`：TUM 格式预测轨迹
- `grid_grad_10_pred_track.mp4`：点跟踪可视化视频
- `traj_plot.pdf`：轨迹对比图

## 数据集评估

### MPI-Sintel
```bash
bash scripts/eval_sintel.sh
```
需要下载 [MPI-Sintel](http://sintel.is.tue.mpg.de/) 和 [groundtruth 相机姿态](http://sintel.is.tue.mpg.de/depth)，目录结构为 `MPI-Sintel-complete/training/{final, camdata_left}`。

### TartanAir-Shibuya
```bash
bash scripts/eval_shibuya.sh
```
需要 [TartanAir-Shibuya](https://github.com/haleqiu/tartanair-shibuya) 数据集。

### Replica
```bash
bash scripts/eval_replica.sh
```
需要 [Semantic-NeRF](https://github.com/Harry-Zhi/semantic_nerf/) 下载的 Replica 数据集。

## 架构概览

### 核心 pipeline（`main/eval.py`）

入口为 `main/eval.py`，使用 [Hydra](https://hydra.cc/) 管理配置。流程：

1. **数据加载** (`main/stream.py`)：三种输入模式 — 图片目录 (`dataset_stream`)、Sintel 格式 (`sintel_stream`)、视频文件 (`video_stream`)，输出 `(timestamp, image, intrinsics)` 迭代器
2. **SLAM 初始化** (`main/leapvo.py` — `LEAPVO.__init__`)：加载 LeapKernel 网络权重
3. **逐帧处理** (`LEAPVO.__call__`)：
   - 预处理：图像存入滑动窗口
   - 生成 patches：`grid_grad_10` 策略在梯度区域采样
   - 位姿初始化：阻尼线性运动模型
   - 每 `kf_stride` 帧：构建因子图边 → 调用网络预测轨迹 → Bundle Adjustment 优化
4. **结果输出**：轨迹保存、视频渲染、evo 指标评估（ATE / RPE）

### 核心模块

#### `main/leapvo.py` — LEAPVO 类
SLAM 系统主控。维护：
- **滑动窗口**（`local_window`）：存储最近 `S_slam=12` 帧图像
- **Patch 缓冲区**（`patches_`）：每帧 `PATCHES_PER_FRAME=100` 个 patch，共 `BUFFER_SIZE=1024` 帧容量
- **因子图**（`ii, jj, kk`）：连接关键帧 patch 与观测帧的边
- **位姿**（`poses_`）：SE(3) 位姿，格式 `(tx, ty, tz, qx, qy, qz, qw)`

关键方法：
- `generate_patches()`：基于图像梯度的 patch 采样
- `predict_target()`：调用 LeapKernel 网络预测点轨迹
- `update()`：Bundle Adjustment 优化位姿和深度
- `keyframe()`：滑出超出 `REMOVAL_WINDOW=20` 的旧帧因子
- `terminate()`：插值缺失位姿，输出完整轨迹

#### `main/leap/leap_kernel.py` — LeapKernel 网络
核心神经网络模块（CVPR 论文核心贡献）：
- `LeapKernel`：主干网络，接受滑动窗口视频 + 查询点，输出跟踪轨迹和可见性
- `BasicEncoder`：CNN 特征提取器（stride=4）
- `UpdateFormer`：时空 Transformer，包含空间注意力和时间注意力
- `CorrBlock`：多尺度相关体积
- `KernelBlock`：基于核函数（线性/RBF）的协方差建模，用于不确定性估计
- `MotionLabelBlock`：动态/静态标签预测
- 支持双向跟踪（`backward_tracking`）以提高鲁棒性

#### `main/backend/` — 后端数学库
- `ba.py`：稀疏 Bundle Adjustment（Schur 消元 + Cholesky 求解），支持 Huber/Cauchy 损失
- `projective_ops.py`：投影变换、反投影、点云重建（CUDA 加速）
- `altcorr/`：高效 patch 相关计算（CUDA）
- `lietorch/`：SE(3) 李代数运算库（基于 Eigen，CUDA 加速）

#### `main/utils.py` — 工具函数
- `load_traj()`：支持 Replica/Sintel/TartanAir/TUM 四种格式的轨迹加载
- `eval_metrics()`：使用 evo 库计算 ATE 和 RPE
- `plot_trajectory()`：轨迹对比图
- `save_trajectory_tum_format()`：保存 TUM 格式轨迹

#### `main/slam_visualizer.py` — 可视化
`LEAPVisualizer` 类，生成带轨迹叠加的视频（支持 rainbow/optical_flow/cool 模式）。

### 配置文件（`configs/`）

四个 Hydra YAML 配置：
- `demo.yaml`：演示运行（默认用于 eval.py）
- `sintel.yaml`：MPI-Sintel 评估
- `shibuya.yaml`：TartanAir-Shibuya 评估
- `replica.yaml`：Replica 评估

配置分为四个部分：
- **`slam`**：SLAM 参数（窗口大小、patch 数量、优化迭代次数、阈值等）
- **`model`**：网络参数（隐藏维度、注意力头数、核函数设置、权重路径 `weights/leap_kernel.pth`）
- **`data`**：数据路径和格式
- **`visualizer`**：可视化参数

### 关键参数速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `slam.PATCHES_PER_FRAME` | 100 | 每帧 patch 数量 |
| `slam.BUFFER_SIZE` | 1024 | 最大帧缓存数 |
| `slam.S_slam` | 12 | 滑动窗口大小 |
| `slam.OPTIMIZATION_WINDOW` | 15 | BA 优化窗口 |
| `slam.REMOVAL_WINDOW` | 20 | 旧帧因子移除窗口 |
| `slam.ITER` | 4 | BA 迭代次数 |
| `slam.kf_stride` | 2 | 关键帧步长 |
| `slam.num_init` | 8 | 初始化所需帧数 |
| `model.S` | 8 | 网络滑动窗口长度 |
| `model.stride` | 4 | 特征提取 stride |

## 数据与权重

- 模型权重：`weights/leap_kernel.pth`（~92MB）
- 示例数据：`data/samples/sintel_market_5/`（50 帧 PNG + calib.txt）
- 标定文件：`calibs/` 目录（Replica 和 TartanAir 的默认标定）
- 标定格式：`fx fy cx cy [dist_coeffs...]`（空格分隔）

## 许可证

代码采用 CC BY-NC 4.0 许可证（仅限非商业用途）。基于 CoTracker、DPVO、ParticleSfM 的代码，遵循其各自的许可证。
