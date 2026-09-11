# 架构与加速范围

## 输出目标

输入为有重叠、有视差的静态场景照片，输出为带 UV 和纹理的三角网格。
项目提供命令行工作流，使用成熟的 SfM/MVS 引擎负责几何求解。

```mermaid
flowchart LR
    A[照片与 EXIF] --> B[COLMAP CPU SIFT / DSP-SIFT]
    B --> C[Taichi CUDA / Vulkan 精确匹配]
    C --> D[COLMAP 几何验证与束调整]
    D --> E[原分辨率去畸变]
    E --> F[OpenMVS PatchMatch 与几何一致性融合]
    F --> G[三角网格与照片一致性细化]
    G --> H[纹理视图选择与原图颜色烘焙]
    H --> I[OBJ + MTL + 纹理 / GLB]
```

## 后端矩阵

| 阶段 | `--backend cuda` | `--backend vulkan` | `--backend cpu` |
| --- | --- | --- | --- |
| 特征提取 | CPU | CPU | CPU |
| SIFT 描述子匹配 | CUDA 计算内核 | Vulkan 计算内核 | CPU 计算内核 |
| 几何验证、相机求解、束调整 | CPU | CPU | CPU |
| PatchMatch 深度估计 | CUDA | CPU | CPU |
| 深度一致性过滤与融合 | 引擎 CPU/GPU 混合流程 | CPU | CPU |
| 网格生成 | CPU | CPU | CPU |
| 网格细化 | CUDA | CPU | CPU |
| 纹理烘焙和导出 | CPU | CPU | CPU |

Vulkan 加速目前覆盖真实的重建特征匹配。Vulkan 路径的稠密阶段使用
OpenMVS CPU 实现。进一步扩大 Vulkan 覆盖面需要
独立实现和验证多视角 PatchMatch、几何一致性以及细化算子。

`--dense-backend cpu` 可以在 CUDA 特征匹配之后显式选择 CPU 深度与细化。
对 CUDA 版 OpenMVS 会传入 `--cuda-device -2`，保证 CPU 选择生效。
显式选择的计算后端必须通过真实内核探测；`auto` 按 CUDA、Vulkan、CPU
的顺序探测，并在报告中记录实际使用的后端。CUDA 自动选择后需要 CUDA 版
OpenMVS；引擎缺失时给出安装提示。

## 匹配算法

特征检测、仿射区域和 DSP-SIFT 由 COLMAP 实现。描述子进行 L2 归一化后，
使用同一份 Taichi 内核计算分块平方欧氏距离。每个块更新两个方向的前两名
距离；最终采用双向 Lowe ratio test、互为最近邻以及绝对距离阈值。

这是精确穷举搜索。工作显存由描述子数组和一个 `tile_size × tile_size`
距离块组成，无需保存整张 `N × M` 距离矩阵。分块改变内存和调度开销，
保留匹配判定。测试使用独立的 NumPy float64 全矩阵结果进行对照。

默认采用所有照片对进行匹配，适合数十至数百张照片的小型重建。
`sequential` 面向有序拍摄序列；它只匹配指定窗口，使用者需保证窗口覆盖
必要的重叠关系。大型无序数据集的检索式配对属于后续扩展。

## 质量默认值

`high` 启用仿射特征与 domain-size pooling、几何验证、全局束调整、
多视角几何一致性、至少三视图融合、网格细化、原图颜色纹理烘焙。
默认保持完整网格密度，纹理使用原始去畸变图像。
`high` 与 `ultra` 使用 `--virtual-face-images 3` 和
`--cost-smoothness-ratio 0.02`，通过共面三角形联合选图改善颜色连续性。

纹理默认关闭 global/local seam leveling，直接投影原图颜色以保留照片细节。
曝光不一致的数据可能保留接缝，需结合参考照片检查纹理质量。

| 参数 | preview | high（默认） | ultra |
| --- | ---: | ---: | ---: |
| 特征图最长边上限 | 1600 | 3200 | 6000 |
| 特征数量配置值 | 4096 | 8192 | 16384 |
| 深度图最长边上限 | 1000 | 3200 | 6000 |
| 深度估计邻居视图 | 5 | 8 | 12 |
| PatchMatch 迭代 | 3 | 5 | 6 |
| 几何一致性迭代 | 2 | 3 | 4 |
| 单张纹理图边长上限 | 4096 | 8192 | 16384 |

COLMAP 的特征数量参数受检测器具体行为影响，实际数量写入阶段结果。
分辨率参数为上限；最终分辨率也受输入图像和引擎内部缩放策略影响。

## 状态与数据保护

- 原图仅用于读取；工作副本保留源照片映射，EXIF 方向统一后使用 ASCII 文件名。
- Windows 文件锁阻止多个进程同时修改同一个输出目录。
- 每个阶段使用独立尝试目录，失败结果和日志保留，续跑创建新的尝试目录。
- 数据库在特征、匹配和验证阶段之间复制，完成阶段的结果保持稳定。
- 续跑核对参数、原图 SHA-256、引擎 SHA-256 和完成阶段的产物 SHA-256。
- 相机注册率默认要求至少 80%，报告列出未注册原图；较小的独立模型保留在 SfM 阶段目录。
- 导出检查三角形、有限顶点、UV、材质和贴图引用，并回读 GLB 核对三角形数量。

`report.json` 记录后端、相机注册率、平均重投影误差、三角形数量、纹理尺寸
和逐阶段耗时。重投影误差描述图像上的拟合程度，真实世界尺寸精度需要
标定、尺度参考和具有真值的数据集进行评估。

## 模块

| 模块 | 职责 |
| --- | --- |
| `config.py` | 参数约束、质量预设 |
| `images.py` | 原图核验、EXIF、输入副本 |
| `matching.py` | CUDA / Vulkan / CPU 共用计算内核 |
| `sfm.py` | COLMAP 特征、几何验证、相机求解与去畸变 |
| `engine.py` | 固定版本 OpenMVS 安装、能力检查与命令构造 |
| `workspace.py` | 文件锁、产物核验、阶段状态和进程管理 |
| `_worker.py` | 隔离原生库与 GPU 上下文，保存原生日志 |
| `pipeline.py` | 端到端调度与质量报告 |
| `artifacts.py` | OBJ 产物核验、GLB 导出 |

## 上游依据

- [COLMAP 3.13 Python API](https://colmap.github.io/legacy/3.13/pycolmap/pycolmap.html)
- [OpenMVS v2.4.0 源码](https://github.com/cdcseacave/openMVS/tree/v2.4.0)
- [OpenMVS 深度估计参数](https://github.com/cdcseacave/openMVS/blob/v2.4.0/apps/DensifyPointCloud/DensifyPointCloud.cpp)
- [OpenMVS 网格细化](https://github.com/cdcseacave/openMVS/blob/v2.4.0/apps/RefineMesh/RefineMesh.cpp)
- [OpenMVS 纹理处理](https://github.com/cdcseacave/openMVS/blob/v2.4.0/apps/TextureMesh/TextureMesh.cpp)
- [Taichi 后端与设备选择](https://docs.taichi-lang.org/docs/global_settings)
