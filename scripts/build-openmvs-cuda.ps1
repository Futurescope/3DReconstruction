param(
    [Parameter(Mandatory = $true)][string]$VcpkgRoot,
    [string]$CudaRoot = $env:CUDA_PATH,
    [int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
Set-Location $projectRoot
if ($Jobs -lt 1) { throw 'Jobs must be >= 1.' }
if (-not $CudaRoot) { throw 'Set CUDA_PATH to a CUDA Toolkit 12.8+ installation.' }
$nvcc = Join-Path $CudaRoot 'bin/nvcc.exe'
if (-not (Test-Path $nvcc)) { throw "Missing CUDA compiler: $nvcc" }
$versionText = & $nvcc --version | Out-String
if ($versionText -notmatch 'release (\d+\.\d+)') { throw 'Cannot identify CUDA version.' }
if ([version]$Matches[1] -lt [version]'12.8') { throw 'CUDA 12.8+ is required for sm_120.' }
$vcpkg = (Resolve-Path $VcpkgRoot).Path
$toolchain = Join-Path $vcpkg 'scripts/buildsystems/vcpkg.cmake'
if (-not (Test-Path $toolchain)) { throw "Missing vcpkg toolchain: $toolchain" }
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { throw 'Install CMake 3.28+.' }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'Install Git.' }
$source = Join-Path $projectRoot '.tools/src/openmvs-v2.4.0'
$build = Join-Path $projectRoot '.tools/build/openmvs-cuda-89-120'
if (-not (Test-Path $source)) {
    git clone --branch v2.4.0 --depth 1 --recurse-submodules https://github.com/cdcseacave/openMVS.git $source
    if ($LASTEXITCODE -ne 0) { throw 'OpenMVS source download failed.' }
}
$tag = git -C $source describe --tags --exact-match
if ($LASTEXITCODE -ne 0 -or $tag -ne 'v2.4.0') { throw 'Source must be at tag v2.4.0.' }
$changes = git -C $source status --porcelain
if ($changes) { throw 'Use a clean OpenMVS source checkout for a reproducible build.' }
$env:VCPKG_ROOT = $vcpkg
$env:CUDA_PATH = (Resolve-Path $CudaRoot).Path
$env:PATH = (Join-Path $env:CUDA_PATH 'bin') + ';' + $env:PATH
# Both real cubins and virtual PTX are requested for Ada and consumer Blackwell.
$configure = @(
    '-S', $source, '-B', $build,
    '-G', 'Visual Studio 17 2022', '-A', 'x64',
    "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
    "-DCUDAToolkit_ROOT=$($env:CUDA_PATH)",
    '-DCMAKE_CUDA_ARCHITECTURES=89;120',
    '-DOpenMVS_MAX_CUDA_COMPATIBILITY=OFF',
    '-DOpenMVS_USE_CUDA=ON',
    '-DOpenMVS_USE_PYTHON=OFF',
    '-DOpenMVS_BUILD_VIEWER=OFF',
    '-DOpenMVS_BUILD_TOOLS=ON'
)
& cmake @configure
if ($LASTEXITCODE -ne 0) { throw 'OpenMVS CMake configuration failed.' }
cmake --build $build --config Release --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw 'OpenMVS build failed.' }
$executable = Get-ChildItem -LiteralPath $build -Filter DensifyPointCloud.exe -Recurse |
    Where-Object { $_.FullName -match 'Release' } | Select-Object -First 1
if (-not $executable) { throw 'DensifyPointCloud.exe was not produced.' }
$cuobjdump = Join-Path $env:CUDA_PATH 'bin/cuobjdump.exe'
if (Test-Path $cuobjdump) {
    $binaryInfo = & $cuobjdump --list-elf $executable.FullName | Out-String
    if ($LASTEXITCODE -ne 0 -or $binaryInfo -notmatch 'sm_89' -or $binaryInfo -notmatch 'sm_120') {
        throw 'CUDA binaries must contain sm_89 and sm_120. Inspect the build output.'
    }
    $binaryInfo | Set-Content -LiteralPath (Join-Path $build 'cuda-architectures.txt') -Encoding utf8
}
Write-Host "Engine built at: $($executable.DirectoryName)"
Write-Host "Run doctor --backend cuda --openmvs-bin `"$($executable.DirectoryName)`" on the target GPU."
