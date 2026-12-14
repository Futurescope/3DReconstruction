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

DJI 等相机生成的 MPO 照片可以直接放进输入目录，包括扩展名为 `.JPG` 的文件。
程序读取第 0 帧，校正 EXIF 方向并保存无损 PNG 工作副本，原文件保持不变。
`01_images` 下的 `image-map.json` 记录源文件、总帧数和所选帧。其他多帧格式仍需先选取单帧。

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
    03_matching/...          照片对断点、匹配数据库、配对表和进度
    04_verification/...      几何验证数据库
    05_sfm/...               相机、稀疏点云与独立求解数据库
    06_undistort/...         原分辨率去畸变图像
    07_mvs_import/...        OpenMVS 场景
    08_depth/...             深度图、稠密点云
    09_mesh/...              初始三角网格
    10_refine/...            保留完整精度的 refined.ply 和 refined.mvs
    10_texture_mesh/...      纹理用网格和减面统计，低于上限时直接引用原件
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
网格细化和原分辨率纹理采样。`preview` 用于较快检查照片覆盖，`ultra` 增加特征、
深度图分辨率和邻居视图，资源需求也相应增加。
`high` 与 `ultra` 对共面三角形联合选择纹理视图，减少照片切换造成的块状色差。

```powershell
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object-ultra --backend cuda --quality ultra
```

小显存设备可先指定 `--dense-size 2400`；这只限制深度估计尺寸，纹理保留源图
分辨率。`--threads 4` 限制 CPU 并行度，默认最多使用 8 个 CPU 线程。
`--tile-size 128` 可以减小 GPU 匹配工作块。

| 质量预设 | 纹理用网格面数上限 | 纹理输入降采样级别 | 单张贴图最大边长 |
| --- | ---: | ---: | ---: |
| `preview` | 500,000 | 1 | 4096 |
| `high` | 2,000,000 | 0 | 8192 |
| `ultra` | 5,000,000 | 0 | 16384 |

- `--max-faces` 只控制纹理和最终 OBJ、GLB 的网格。超过上限时从完整细化结果生成独立副本。
  `0` 直接使用全精度网格，面数多时会显著增加烘焙、导出和查看的开销。
- `--texture-resolution-level` 可取 0 到 4。0 使用去畸变原图，每升一级将采样宽高各减半，
  受引擎的最小分辨率限制。大场景试跑可用 1，精细纹理可用 0。
- `--texture-size` 控制每张贴图的边长上限，支持 256 到 16384 之间的 2 的幂。
  引擎可生成多张贴图。如果单个纹理块放不下，可增大边长或提高降采样级别后续跑。
- `--seam-leveling` 默认 `none` 保留原图颜色，可选 `local`、`global`、`both` 校正接缝。

Windows 的计算子进程以低于正常的优先级运行。可用 `--memory-limit-mb 24576` 限制单个
计算子进程的常驻内存（MiB），用 `--min-free-disk-gb 20` 在输出盘保留 20 GiB。
两项默认均为 0，表示关闭。启用后约每 2 秒检查一次，触发时停止当前子进程，
保留已完成阶段。采样期间可能短暂超过阈值，内存值不含显存。

匹配阶段缓存已归一化的描述子及其设备数组，默认缓存预算为 128 MiB。
`--descriptor-cache-mb 64` 可降低缓存预算，`0` 关闭缓存；当前照片对和匹配工作区
仍需额外内存。缓存淘汰和工作块调整保持相同的精确匹配判定。

### 照片配对

默认 `--pairing auto` 在 48 张以内穷举所有照片对，更大的照片集采用混合配对。
如果相邻窗口已覆盖整圈，也会穷举。所有模式都使用完整的单张照片特征做精确匹配。

| 模式 | 使用方式 |
| --- | --- |
| `auto` | 默认选择，兼顾小样例和大批量照片 |
| `hybrid` | 匹配相邻视角和首尾照片，再按画面相似度查找跨圈或远距离视角 |
| `exhaustive` | 比较所有照片对，适合需要全量覆盖或核对质量的任务 |
| `sequential` | 只比较文件顺序相邻的照片，适合连续单向拍摄 |

`--overlap` 默认 15，按原图相对路径排序，建议使用补零的文件名。
每圈张数固定、各圈按顺序连续存放时，可以用 `--ring-size 30` 表示每圈 30 张。
程序会额外连接每圈首尾，并匹配相邻圈对应位置及附近视角。每圈张数不同时省略该参数。

混合配对完成几何验证后，若某张照片只有少于两个有效邻居，程序会补算它与其余照片的配对。
发现多个互不连通的照片组时，会补算组间配对。补算执行一轮，并复用已有的匹配记录。
画面相似度检索可能漏掉个别重叠视角。检查相机注册率、未注册照片和模型覆盖情况，
需要全量核对时在原命令中使用 `--pairing exhaustive --resume`。

AMD 显卡使用 `--backend vulkan`。可先在本机运行以下可选测速，比较不同分块大小。
脚本会校验每次匹配结果，并输出预热后耗时中位数和最快的 `--tile-size`。

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_matching.py --backend vulkan
```

### 续跑与错误

```powershell
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object --backend vulkan --resume
```

续跑使用相同原图和输出路径。命令行沿用上次保存的参数，只需给出要调整的项。
自定义引擎目录需再次指定 `--openmvs-bin`。用 `--no-single-camera` 可取消共享内参。
项目核对输入、阶段参数、引擎和已完成产物，并复用可用阶段。
参数或引擎改变时，从最早受影响的阶段及其后续阶段重算，保留旧产物与配置历史。
调整线程、分块、缓存、内存和磁盘限制时，已完成阶段继续复用。

已有完整细化网格时，可以直接调整减面或纹理。下面的两个命令依次执行时，第二次复用第一次的减面副本。

```powershell
# 从完整细化网格生成 200 万面以内的副本，先用较低纹理采样分辨率检查覆盖
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object --resume --max-faces 2000000 --texture-resolution-level 1 --texture-size 8192

# 保留减面结果，只用原图分辨率重新烘焙并导出
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object --resume --texture-resolution-level 0
```

修改面数上限时始终从 `10_refine` 重新生成副本。历史版本保留在各自的尝试目录中。
报告的 `outputs.refined_ply`、`outputs.refined_mvs` 指向高精度原件，`outputs.texture_ply`
指向本次纹理用网格，`texture_mesh` 记录原始面数、目标上限和实际面数。
旧任务如果使用预先转换的 PNG，续跑时仍使用原 PNG 目录。直接读取 MPO 时请新建输出目录。

匹配中断时也可以使用 `--resume`。每对照片算完后独立保存，未达到 15 个匹配点的
照片对也会记录。保留整个输出目录，包括 `work/03_matching/pairs-*.sqlite3` 及其附属文件。
原有旧版运行会从同一特征库、后端和阈值对应的日志与数据库中导入可确认的进度。
混合配对会保留可复用的已达标照片对。切换匹配后端、设备、阈值或特征库时使用独立断点。

查看控制台或本次匹配目录中的 `progress.json` 了解已处理、已复用和已达标的照片对数。
OpenMVS 和导出子进程在各自的尝试目录下更新 `progress.json`，记录运行时间、当前步骤、
内存、可用磁盘和日志静默时间。百分比和剩余秒数对应当前步骤，缺少可靠数据时为 `null`。
完成后 `report.json` 的 `matching` 字段记录实际配对方式、处理总数、复用数和几何验证结果。
续跑依赖原有路径。在另一台主机的新目录验证时，使用新输出目录开始重建。

例如，降低深度图尺寸后续跑，保留特征、匹配与相机求解结果：

```powershell
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object --backend vulkan --dense-size 2400 --resume
```

`--resume` 要求输出目录已有运行记录。原图或项目版本变化时使用新的输出目录。
旧记录缺少阶段设置时，可以调整减面、纹理和资源参数，其余参数沿用原值。
`report.json` 记录运行与失败状态；失败记录包含阶段和错误信息。

重做纹理时，在原命令后添加 `--resume --restart-from texture`。也支持
`depth`、`refine`、`export`；该阶段及后续阶段创建新产物，历史记录和旧文件保留。
同时修改上游参数时，从更早受影响的阶段开始重算。

- 相机注册比例不足：查看 SfM 阶段的 `sfm-quality.json` 与原图映射，补拍连接视图。
- 显存或内存不足：查看对应阶段 `process.log`，降低深度尺寸或 CPU 线程后使用 `--resume`。
- 重复照片：根据错误中的文件名移出重复副本，保留相互重叠的独立视角。
- 多个独立场景：报告列出所有稀疏模型，选择照片最多的模型继续，并检查默认 80% 注册阈值。
- 显式 CUDA 配置需要 CUDA 版 OpenMVS；`doctor` 会检查，运行时核对设备初始化日志。

## 远程分发与进度查询

本机使用 OpenSSH 的 `ssh` 和 `scp`，目标 Windows 主机需支持非交互式 SSH 登录和
PowerShell。以下命令在本地项目根目录执行，将示例主机和路径换成实际值。

```powershell
$target = 'user@workstation'
$job = 'E:/reconstruction/job01'
.\.venv\Scripts\python.exe .\scripts\remote_ops.py deploy $target $job --with-cpu-engine
```

`deploy` 创建新的任务目录，校验压缩包 SHA-256 后解压到 `project/`。已有目录会触发
错误。默认仅分发重建源码、项目说明、依赖清单和安装运行脚本。加上 `--with-cpu-engine`
会一并上传本机已安装的 OpenMVS CPU 引擎。照片由目标主机提供。

在远端 `project/` 下执行 `.\scripts\setup.ps1`，按上文运行重建，并将 `--output`
设为任务目录下的 `result`。生成 `report.json` 后，在本机查询该输出目录。

```powershell
.\.venv\Scripts\python.exe .\scripts\remote_ops.py status $target "$job/result" --tail 5
.\.venv\Scripts\python.exe .\scripts\remote_ops.py status $target "$job/result" --watch 30
```

`status` 显示状态、最近的流水线日志和已导出的模型路径。`--watch 30` 每 30 秒查询一次，
任务完成或失败时退出，失败时返回非零退出码。按 Ctrl+C 可结束本地监控，远端任务继续运行。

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
独立 NumPy float64 全矩阵参考比较，并覆盖缓存复用、数据库隔离、文件锁、参数变更续跑、
失败状态和多材质纹理导出。GLB 回读核对几何、UV、材质参数、纹理像素及绑定关系。

可选的离屏视觉检查依赖 pyrender、pyglet 和 SciPy，已列入 `visual` 安装选项：

```powershell
uv pip install --python .venv/Scripts/python.exe -e '.[visual]'
.\.venv\Scripts\python.exe scripts\render_check.py .\runs\demo
```

默认关闭 OpenMVS 的全局及局部接缝校正，纹理保留源照片颜色。可用 `--seam-leveling both` 对比校正效果。
曝光差异较大的照片可能出现接缝，拍摄时应尽量锁定曝光。
视觉检查会记录渲染与参考照片亮度；样例可增加 `--max-dark-mismatch 0.05` 检查黑斑回归。

## 拍摄与质量边界

使用清晰、曝光稳定、相邻视图有充分重叠的照片，围绕对象拍摄多个高度，覆盖顶部和凹陷。
固定焦距通常更易稳定求解；玻璃、镜面、纯色表面和移动物体需要额外的拍摄处理。
本项目按静态场景与移动相机建模，转台拍摄应先处理静止背景的干扰。

生成的尺度来自视觉重建，默认使用任意单位；真实尺寸需要标定或已知长度参考。
表面孔洞、背面和遮挡区域取决于照片覆盖，网格闭合性在具体数据上验收。

上游引擎与数据来源见 [第三方说明](THIRD_PARTY_NOTICES.md)。
