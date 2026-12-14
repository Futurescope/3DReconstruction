# 架构与加速范围

## 输出目标

输入为有重叠、有视差的静态场景照片，输出为带 UV 和纹理的三角网格。
项目提供命令行工作流，使用成熟的 SfM/MVS 引擎负责几何求解。

```mermaid
flowchart LR
    A[照片与 EXIF] --> B[COLMAP CPU SIFT / DSP-SIFT]
    B --> C[照片配对与 Taichi 精确匹配]
    C --> V[COLMAP 几何验证]
    V -->|混合配对按需补算一次| C
    V --> D[相机求解与束调整]
    D --> E[原分辨率去畸变]
    E --> F[OpenMVS PatchMatch 与几何一致性融合]
    F --> G[三角网格与照片一致性细化]
    G --> T[保留细化原件，按面数上限生成纹理网格]
    T --> H[纹理视图选择与原图颜色烘焙]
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

每个候选照片对都对完整描述子做精确搜索。设备端按特征维度连续存储一组描述子，
一次计算 4 × 4 个距离，按原顺序累加各维的平方差。边缘补齐到 4 的倍数，
双向最近邻搜索只读取实际有效范围。距离缓冲区按条带复用，宽度为向上取整到 4
的倍数的 `tile_size`，高度为宽度的 16 倍且最多 4096 行。默认距离缓冲区为 4 MiB。
测试使用独立的 NumPy float64 全矩阵结果进行对照。

归一化描述子和设备数组使用 LRU 缓存，默认保留预算为 128 MiB，可通过
`--descriptor-cache-mb` 调整。预算包括缓存的主机、设备描述子和有效性标记；
当前照片对、工作区和原生运行时另需内存。超过预算的条目用于当前匹配后释放。
阶段结果记录缓存命中数、读取次数和保留字节数。

默认 `auto` 在照片数不超过 `max(48, 2 × overlap + 1)` 时全量配对，超过后采用
`hybrid`。也可以显式选择 `exhaustive` 全量配对或 `sequential` 顺序窗口。

混合配对使用文件顺序的环形窗口，并从本次照片的 SIFT 描述子中固定种子采样，
构造最多 1024 个视觉词。检索阶段每图最多采样 2048 个描述子，统计视觉词频次，
平方根归一化并减去全组均值，再按余弦相似度选择窗口以外的 12 个视角及其前后
各两张照片。`--ring-size` 还会加入每圈的闭合边、相邻圈同位置及前后两个视角。
候选对去重，按工作照片名称顺序处理。抽样只用于选择照片对。

几何验证以至少 15 个内点作为有效连接。对少于两个有效连接的照片尝试其余所有视角，
对不同连通分量之间的照片补算组间配对。补算最多一轮，保留首轮记录并重新验证。
注册率、重投影误差过滤和多视图融合条件沿用原有质量设置。

## 质量默认值

`high` 启用仿射特征与 domain-size pooling、几何验证、全局束调整、
多视角几何一致性、至少三视图融合、网格细化、原图颜色纹理烘焙。
建网、细化均保持完整网格密度。高精度网格和场景独立存放在 `10_refine`。
`10_texture_mesh` 只读取 PLY 文件头统计面数。超出上限时，使用
[ReconstructMesh 的网格清理路径](https://github.com/cdcseacave/openMVS/blob/v2.4.0/apps/ReconstructMesh/ReconstructMesh.cpp)
加载细化网格，按 `--target-face-num` 简化副本，关闭额外平滑、补洞、裁剪和尖刺清理。
副本面数通过检查后，`TextureMesh` 直接使用对应的场景。上限为 0 或原件面数已达标时直接引用原件。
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
| 纹理网格面数上限 | 500,000 | 2,000,000 | 5,000,000 |
| 纹理输入降采样级别 | 1 | 0 | 0 |
| 单张纹理图边长上限 | 4096 | 8192 | 16384 |

COLMAP 的特征数量参数受检测器具体行为影响，实际数量写入阶段结果。
分辨率参数为上限；最终分辨率也受输入图像和引擎内部缩放策略影响。

## 状态与数据保护

- 原图仅用于读取。MPO 选取第 0 帧，工作副本保留源照片映射，EXIF 方向统一后使用 ASCII 文件名。
- 输入扫描通过 SHA-256 检查重复照片，并在错误中列出源文件名。
- Windows 文件锁阻止多个进程同时修改同一个输出目录。
- 每个阶段使用独立尝试目录，失败结果和日志保留，续跑创建新的尝试目录。
- 数据库在特征、匹配和验证阶段之间复制，完成阶段的结果保持稳定。
- 匹配断点存放在尝试目录以外的独立 SQLite 数据库中。版本、特征库 SHA-256、后端、
  设备、比值和距离阈值共同确定断点文件。每个照片对单独提交，保存匹配数、达标的
  索引及校验值。复用时重新生成本轮数据库和配对表，单条数据损坏会触发该对重算。
- 导入旧记录时只读取相同参数和特征库路径的匹配日志，对达标项核对旧数据库副本里的
  索引数。新一轮混合配对保留复用库中已发现的达标连接。顺序模式只输出窗口内的配对。
- 续跑核对原图和完成阶段的产物 SHA-256；输入或项目版本变化时使用新目录。
- 阶段设置记录影响结果的参数及所用引擎。参数或引擎改变时，从最早受影响的阶段
  归档并重算；线程数、分块尺寸和描述子缓存预算作为资源参数，保留已完成结果。
- `manifest.json` 保存阶段配置、归档的参数与产物记录；`report.json` 反映运行和失败状态。
- 面数上限只影响 `10_texture_mesh` 及其后续阶段。纹理采样、贴图边长、接缝校正只影响
  `11_texture` 及导出。旧版已完成烘焙的任务沿用全精度网格和原图采样。
- OpenMVS 的控制台和原生日志按文件偏移增量读取。百分比与剩余时间来自当前处理步骤，
  多轮深度估计或细化会重新计数。导出使用独立子进程，和原生阶段一样接受内存和磁盘检查。
- 相机注册率默认要求至少 80%，报告列出未注册原图；较小的独立模型保留在 SfM 阶段目录。
- 导出检查三角形、有限顶点、UV、材质和贴图引用；GLB 回读逐网格核对拓扑、
  顶点、UV、材质参数、纹理像素及其绑定，允许格式要求的浮点精度转换。

`report.json` 记录后端、相机注册率、平均重投影误差、三角形数量、纹理尺寸
和逐阶段耗时。重投影误差描述图像上的拟合程度，真实世界尺寸精度需要
标定、尺度参考和具有真值的数据集进行评估。

## 模块

| 模块 | 职责 |
| --- | --- |
| `config.py` | 参数约束、质量预设、阶段设置 |
| `images.py` | 原图核验、EXIF、输入副本 |
| `matching.py` | CUDA / Vulkan / CPU 共用计算内核、描述子缓存与工作区复用 |
| `pairing.py` | 顺序和环形配对、视觉词检索、几何连接检查 |
| `checkpoints.py` | 照片对级别的事务记录、校验和旧进度导入 |
| `sfm.py` | COLMAP 特征、几何验证、相机求解与去畸变 |
| `engine.py` | 固定版本 OpenMVS 安装、能力检查与命令构造 |
| `workspace.py` | 文件锁、产物核验、阶段状态和进程管理 |
| `progress.py` | OpenMVS 日志进度、进程资源采样及阈值检查 |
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
