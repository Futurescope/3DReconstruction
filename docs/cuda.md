# CUDA 部署：RTX 40 / RTX 50

目标是 RTX 4060 至 RTX 4090 的 Ada 消费级显卡，以及 RTX 5060 至 RTX 5090
的 Blackwell 消费级显卡。CUDA 路径的内核执行和完整重建需在目标 NVIDIA 显卡上验收。

## 架构与构建目标

| 显卡系列 | Compute Capability | 构建目标 |
| --- | --- | --- |
| RTX 40 系列 | 8.9 | `sm_89` |
| RTX 50 系列 | 12.0 | `sm_120` |

来源：[NVIDIA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus)。
原生编译 `sm_120` 需要 CUDA Toolkit 12.8 或更新版本，依据
[CUDA 12.8 架构支持](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-features-archive/index.html)。

Taichi 1.7.4 的 CUDA 后端将编译目标上限设为 `sm_86`，使用 LLVM 生成 PTX，
再由 NVIDIA 驱动处理。其 Windows 后端动态加载 `nvcuda.dll`，运行匹配内核
使用 NVIDIA 驱动。PTX 前向兼容为新卡执行提供了依据；每张目标显卡仍需运行
`doctor` 的内核正确性检查。

- [Taichi 1.7.4 CUDA 目标选择](https://github.com/taichi-dev/taichi/blob/v1.7.4/taichi/rhi/cuda/cuda_context.cpp)
- [Taichi CUDA 驱动加载](https://github.com/taichi-dev/taichi/blob/v1.7.4/taichi/rhi/cuda/cuda_driver.cpp)
- [NVIDIA Blackwell PTX 兼容规则](https://docs.nvidia.com/cuda/archive/12.8.0/blackwell-compatibility-guide/index.html)

## 官方预编译引擎

```powershell
.\scripts\setup.ps1 -DenseBackend cuda
.\scripts\reconstruct.ps1 doctor --backend cuda --json .\runs\cuda-doctor.json
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object-cuda --backend cuda
```

安装器使用 OpenMVS `v2.4.0` 官方 CUDA 包，并根据 GitHub 发布元数据核对大小
和可用的 SHA-256 摘要，并在安装目录记录下载来源与文件哈希。
`doctor` 检查五个可执行程序能否启动，以及深度和细化程序是否公开
`--cuda-device` 参数。完整 cubin/PTX 覆盖范围需使用 CUDA 工具核验。

## 面向两代显卡的显式构建

需要 Visual Studio 2022 C++ Build Tools、CMake 3.28+、Git、vcpkg 和
CUDA Toolkit 12.8+。下面的脚本克隆固定 OpenMVS 标签并明确请求 `89;120`
两组原生代码及 PTX，避免依赖构建机器的显卡自动选择。

```powershell
# 将 vcpkg 放在项目的 .tools/vcpkg，CUDA Toolkit 路径由 CUDA_PATH 提供
.\scripts\build-openmvs-cuda.ps1 -VcpkgRoot .\.tools\vcpkg -CudaRoot $env:CUDA_PATH
```

完成后使用脚本输出的二进制目录：

```powershell
.\scripts\reconstruct.ps1 doctor --backend cuda --openmvs-bin .\.tools\build\openmvs-cuda-89-120\bin\Release
.\scripts\reconstruct.ps1 run --images .\data\object --output .\runs\object-cuda --backend cuda --openmvs-bin .\.tools\build\openmvs-cuda-89-120\bin\Release
```

脚本在存在 `cuobjdump` 时验证 DensifyPointCloud 包含 `sm_89` 和 `sm_120`。
构建完成后按下一节步骤验证目标显卡上的实际执行。
源码依据：[OpenMVS CUDA CMake 配置](https://github.com/cdcseacave/openMVS/blob/v2.4.0/CMakeLists.txt)。

## 显卡验收

1. `nvidia-smi` 确认实际显卡与驱动，`doctor --backend cuda` 执行匹配内核正确性检查。
2. 下载示例照片，用 `--backend cuda --quality preview` 跑完整重建。
3. 确认深度和细化日志包含实际 CUDA 设备初始化；项目也会检查这些记录。
4. 核对报告的相机注册率、误差、网格与纹理，并与 Vulkan/CPU 路径进行比较。
5. 在 RTX 40 和 RTX 50 各选择一张目标卡验收后，记录驱动、包哈希和结果。

8 GB 显存可先使用 `--quality high --dense-size 2400`。这个参数只限制深度
估计尺寸，纹理保留输入分辨率。显存适配值需要结合照片尺寸和视图数量实测；
项目会保留显存不足时的原生日志，调整参数后通过 `--resume` 复用仍适用的阶段。
