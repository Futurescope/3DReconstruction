# 验证指南

在 Windows x64 和 Python 3.11/3.12 环境中完成安装后，按以下步骤检查计算后端、
重建产物和纹理质量。依赖版本见 `requirements.lock`。

## 环境与正确性检查

```powershell
.\scripts\reconstruct.ps1 doctor --backend vulkan
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src tests scripts/render_check.py

# 在目标 GPU 上检查匹配内核；NVIDIA 显卡可将 vulkan 改为 cuda
$env:RECON_TEST_BACKEND = 'vulkan'
.\.venv\Scripts\python.exe -m pytest -q
Remove-Item Env:RECON_TEST_BACKEND
```

现有测试覆盖分块与缓存匹配相对 NumPy float64 参考结果的一致性、缓存容量、
重复照片、数据库隔离、文件锁、参数调整后的阶段复用，以及失败报告和产物保留。
配对测试覆盖环绕、跨圈、非相邻相似照片和几何连接补算。断点测试使用真实 COLMAP
数据库，模拟中断、旧记录导入、阈值调整和单条断点损坏。
导出测试包含多材质场景、有效但错误的 UV、纹理交换、材质参数变化与纹理像素损坏。

## AMD 显卡匹配测速

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_matching.py --backend vulkan --features 9237 --tiles 128 256 512 1024
```

脚本比较相同的两组已上传描述子，每组的顺序经过随机置换。先预热，再校验每个
特征的对应关系并比较耗时中位数。多显卡主机可以用 `--gpu-index` 选择设备。
实际重建仍需计入照片配对、数据读取、几何验证等耗时。

对超过 48 张照片的数据集，使用默认窗口和 `--pairing auto` 运行，在匹配过程中
中断并使用相同参数加 `--resume` 续跑。核对进度和报告的 `reused_pairs`。
对照全量重建时，保持其余参数不变，使用 `--pairing exhaustive --resume` 补算。
在 `manifest.json` 的历史记录中查看上一轮报告，对比注册照片、误差和网格覆盖。

## AMD 主机从高精度网格续跑

已有任务可从完成的 `10_refine` 继续。将下面两条路径换成原任务的输入和输出目录，
保留原来的 OpenMVS 引擎。如果当时使用的是转换后的 PNG，继续指定该批 PNG。

```powershell
$images = '.\data\object'
$run = '.\runs\object'
$before = Get-Content (Join-Path $run 'manifest.json') -Raw | ConvertFrom-Json
$before.stages.'10_refine'.status

# 先用 200 万面和原分辨率纹理
.\scripts\reconstruct.ps1 run --images $images --output $run --resume --max-faces 2000000 --texture-resolution-level 0 --texture-size 8192
$after = Get-Content (Join-Path $run 'manifest.json') -Raw | ConvertFrom-Json
$before.stages.'10_refine'.folder -eq $after.stages.'10_refine'.folder
$report = Get-Content (Join-Path $run 'report.json') -Raw | ConvertFrom-Json
$report.texture_mesh
$report.outputs
$report.stages_seconds
```

检查细化目录比较结果为 `True`，原件保留在 `outputs.refined_ply` 和 `outputs.refined_mvs`。
`texture_mesh.faces` 应不超过 200 万，原件较小时直接复用。放大检查屋檐、细杆、
窗框和轮廓是否丢失细节。想提高几何细节，可使用相同路径加 `--resume --max-faces 5000000`。
只想比较纹理速度，可用 `--resume --texture-resolution-level 1`，核对
`10_texture_mesh` 的目录保持不变，比较两次 `11_texture` 耗时和纹理清晰度。

在另一个 PowerShell 窗口中，将 `$run` 设为同一输出路径，查看正在执行的阶段。

```powershell
$manifest = Get-Content (Join-Path $run 'manifest.json') -Raw | ConvertFrom-Json
$manifest.stages.PSObject.Properties | Where-Object { $_.Value.status -eq 'running' } | ForEach-Object {
    $file = Join-Path $run $_.Value.folder 'progress.json'
    if (Test-Path -LiteralPath $file) { Get-Content -LiteralPath $file -Raw }
}
```

原生进度中的 `phase`、`percent` 和 `eta_seconds` 描述当前步骤。结合 `cpu_percent`、
`rss_mb`、`free_disk_gb` 和 `quiet_seconds` 判断是否有资源压力或日志长时间没有更新。
调整资源限制后可以继续使用 `--resume`。中断的原生步骤从该步骤开头重试。

## 完整重建

示例使用 OpenMVG 的 Sceaux Castle 照片，版权属于 Pierre MOULON（2012）。
下载器在 `data/SceauxCastle/source.json` 保存来源、提交版本和下载校验值。

```powershell
.\scripts\reconstruct.ps1 download-sample --output .\data\SceauxCastle
.\scripts\reconstruct.ps1 run --images .\data\SceauxCastle\images --output .\runs\demo --backend vulkan --quality high --single-camera
```

已有样例时直接使用现有照片。重建输出使用新的空目录；继续相同输入的运行时，
在原命令后添加 `--resume`，核验并复用已完成的阶段。调整影响结果的参数时，
从相应阶段及后续阶段重算；仅调整线程数、分块或缓存预算时复用已完成结果。

完成后检查 `runs/demo/report.json` 和 `manifest.json`：

- 确认实际匹配后端、稠密重建后端和全部阶段状态。
- 核对相机注册率、未注册照片、稀疏点数和平均重投影误差。
- 检查三角形数量、退化三角形统计、纹理尺寸及 OBJ/GLB 输出路径。
- 在支持 glTF 的工具中打开 GLB，并将模型与原始照片对照。

计算耗时、网格密度和纹理尺寸取决于照片、质量配置及硬件，应以每次运行报告为准。
导出器保留 UV 接缝顶点，因此顶点统计包含纹理坐标拆分。

## 纹理验收

安装 `visual` 可选依赖后，使用恢复的相机内参和位姿渲染最终 GLB：

```powershell
uv pip install --python .venv/Scripts/python.exe -e '.[visual]'
.\.venv\Scripts\python.exe scripts\render_check.py .\runs\demo
```

脚本生成 `render-check.png` 和 `render-check.json`，记录模型覆盖比例、渲染与参考照片
的平均亮度，以及照片明亮而渲染发黑的像素比例。发黑像素定义为渲染 RGB 均值小于 20、
对应照片 RGB 均值大于 60，并在模型覆盖区域内统计。

使用 `--max-dark-mismatch` 可以为固定数据集设置验收阈值。阈值应根据参考照片和
人工对照确定；曝光差异、遮挡和材质都会影响该指标。

纹理默认保留原图颜色，关闭全局及局部接缝校正。`high` 和 `ultra` 通过共面三角形
联合选择纹理视图改善颜色连续性，具体参数见 [架构说明](architecture.md)。

## 验证范围

CUDA 路径需要在目标 NVIDIA 显卡上验证匹配内核、稠密重建和网格细化的实际执行。
显式 `sm_89;sm_120` 构建脚本及检查步骤见 [CUDA 部署](cuda.md)。

建筑样例的照片覆盖有限；实际物体还需检查背面、底面和遮挡区域。当前导出保留引擎
生成的拓扑，退化三角形统计用于辅助检查。重投影误差衡量图像拟合，真实尺寸精度
需要尺度参考和真值数据另行评估。
