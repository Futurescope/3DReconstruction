# 多视角照片三维重建

从一组有重叠的照片生成 **带纹理的三角网格**，同时输出 `OBJ + MTL + 纹理图片`
和内嵌纹理的 `GLB`。默认采用质量优先配置，提供 CUDA、Vulkan 和 CPU 计算后端。

**加速范围：CUDA 加速特征匹配、深度估计和网格细化；Vulkan 加速特征匹配，
随后使用 CPU 完成稠密重建和网格处理。** 两条路径都经过完整几何求解和纹理烘焙。
详细矩阵见 [架构说明](docs/architecture.md)。

## 环境

- Windows x64、PowerShell 7、Python 3.11/3.12；安装脚本选择 Python 3.12。
- [uv](https://docs.astral.sh/uv/getting-started/installation/) 管理项目内的虚拟环境。
- Vulkan 使用支持 Vulkan 计算的显卡与厂商驱动；运行时通过真实内核验证。
- CUDA 面向 RTX 40/50 消费级显卡，部署与编译说明见 [CUDA 支持](docs/cuda.md)。
- 官方 OpenMVS 2.4.0 引擎安装在 `.tools`，原图和重建都在本地处理。

使用 `doctor` 检查目标设备的计算后端与引擎，再通过示例数据验收完整流程。
项目包含显式 `sm_89;sm_120` CUDA 构建脚本。

## 安装

在项目目录执行：

```powershell
# Vulkan / CPU 路径
.\scripts\setup.ps1

# NVIDIA CUDA 路径
.\scripts\setup.ps1 -DenseBackend cuda
```

脚本把 Python 环境、依赖缓存和引擎放在项目目录下。Python 依赖版本保存在
`requirements.lock`。首次安装需要联网下载依赖，正常重建使用本地文件。

安装完成后执行下一节的环境检查和重建命令。

## 重建

```powershell
# 检查 GPU 运算与 OpenMVS 引擎
.\scripts\reconstruct.ps1 doctor --backend vulkan

# 质量优先，输出目录使用一个新文件夹
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object --backend vulkan

# NVIDIA 显卡
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object-cuda --backend cuda
```

`--backend auto` 按 CUDA、Vulkan、CPU 顺序探测，报告记录实际后端。
显式选择 `cuda` 或 `vulkan` 时，后端初始化或运算失败会终止并给出日志位置。

同一台相机、相同焦距和相同图片尺寸的照片可以添加 `--single-camera`，
使用共享内参。混用相机或改变焦距时使用默认模式。已知内参可通过
`--camera-model` 与 `--camera-params` 传入 COLMAP 格式参数。

### 输出

```text
runs/object/
  report.json                后端、质量指标、OBJ/GLB 的准确路径
  manifest.json              阶段状态、输入与产物校验值
  pipeline.log               总体运行日志
  work/
    01_images/...            原图映射与工作副本
    02_features/...          特征数据库
    03_matching/...          GPU 匹配和配对表
    04_verification/...      几何验证数据库
    05_sfm/...               相机、稀疏点云与独立求解数据库
    06_undistort/...         原分辨率去畸变图像
    07_mvs_import/...        OpenMVS 场景
    08_depth/...             深度图、稠密点云
    09_mesh/...              初始三角网格
    10_refine/...            照片一致性网格细化
    11_texture/...           纹理烘焙
    12_export/...            OBJ、MTL、纹理、GLB、网格检查报告
```

查看最终路径：

```powershell
$report = Get-Content .\runs\object\report.json -Raw | ConvertFrom-Json
$report.outputs
```

GLB 可作为单个文件导入 Blender 等支持 glTF 的工具；OBJ 和同目录的 MTL、
贴图文件需要一起保留。产物目录中的随机名称用于保存每一次独立阶段尝试。

### 质量与资源

默认 `--quality high` 开启仿射/DSP-SIFT、严格几何验证、多视图一致性、
网格细化和原分辨率纹理烘焙。`preview` 用于较快检查照片覆盖，`ultra` 增加特征、
深度图分辨率和邻居视图，资源需求也相应增加。
`high` 与 `ultra` 对共面三角形联合选择纹理视图，减少照片切换造成的块状色差。

```powershell
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object-ultra --backend cuda --quality ultra
```

小显存设备可先指定 `--dense-size 2400`；这只限制深度估计尺寸，纹理保留源图
分辨率。`--threads 4` 限制 CPU 并行度，默认最多使用 8 个 CPU 线程。
`--tile-size 128` 可以减小 GPU 匹配工作块。

默认穷举所有照片对，优先保证无序照片的连接覆盖。连续有序拍摄可指定
`--pairing sequential --overlap 20`，只匹配附近的照片。

### 续跑与错误

```powershell
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object --backend vulkan --resume
```

续跑使用原来的参数和原图。项目核对输入、参数、引擎和已完成产物，并跳过
完整阶段；失败阶段使用新的工作子目录。参数改变时选择新的输出目录。

重做纹理时，在原命令后添加 `--resume --restart-from texture`。也支持
`depth`、`refine`、`export`；该阶段及后续阶段创建新产物，历史记录和旧文件保留。

- 相机注册比例不足：查看 SfM 阶段的 `sfm-quality.json` 与原图映射，补拍连接视图。
- 显存或内存不足：查看对应阶段 `process.log`，降低深度尺寸或 CPU 线程后创建新运行。
- 多个独立场景：报告列出所有稀疏模型，选择照片最多的模型继续，并检查默认 80% 注册阈值。
- 显式 CUDA 配置需要 CUDA 版 OpenMVS；`doctor` 会检查，运行时核对设备初始化日志。

## 示例验证

```powershell
.\scripts\reconstruct.ps1 download-sample --output .\data\SceauxCastle
.\scripts\reconstruct.ps1 run --images .\data\SceauxCastle\images --output .\runs\demo --backend vulkan --quality preview --single-camera
```

示例来自 [OpenMVG Sceaux Castle](https://github.com/openMVG/ImageDataset_SceauxCastle)，
摄影版权为 Pierre MOULON（2012）。下载器保留原始说明，并记录提交版本和压缩包哈希。
已有样例时直接使用 `data/SceauxCastle/images`。

重建完成后检查 `report.json` 中的相机注册率、重投影误差、网格和纹理指标。
完整检查步骤见 [验证指南](docs/verification.md)。

## 开发与测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src tests scripts/render_check.py

# 在真实 Vulkan 显卡上运行同一组正确性测试
$env:RECON_TEST_BACKEND = 'vulkan'
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:RECON_TEST_BACKEND
```

`RECON_TEST_BACKEND=cuda` 可用于 NVIDIA 实机匹配验证。测试将 GPU 分块结果与
独立 NumPy float64 全矩阵参考比较，并覆盖数据库隔离、文件锁、续跑完整性和纹理导出。

可选的离屏视觉检查依赖 pyrender、pyglet 和 SciPy，已列入 `visual` 安装选项：

```powershell
uv pip install --python .venv/Scripts/python.exe -e '.[visual]'
.\.venv\Scripts\python.exe scripts\render_check.py .\runs\demo
```

默认关闭 OpenMVS 的全局及局部接缝校正，纹理保留源照片颜色。
曝光差异较大的照片可能出现接缝，拍摄时应尽量锁定曝光。
视觉检查会记录渲染与参考照片亮度；样例可增加 `--max-dark-mismatch 0.05` 检查黑斑回归。

## 拍摄与质量边界

使用清晰、曝光稳定、相邻视图有充分重叠的照片，围绕对象拍摄多个高度，覆盖顶部和凹陷。
固定焦距通常更易稳定求解；玻璃、镜面、纯色表面和移动物体需要额外的拍摄处理。
本项目按静态场景与移动相机建模，转台拍摄应先处理静止背景的干扰。

生成的尺度来自视觉重建，默认使用任意单位；真实尺寸需要标定或已知长度参考。
表面孔洞、背面和遮挡区域取决于照片覆盖，网格闭合性在具体数据上验收。

上游引擎与数据来源见 [第三方说明](THIRD_PARTY_NOTICES.md)。
