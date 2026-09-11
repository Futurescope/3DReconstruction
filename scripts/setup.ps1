param(
    [ValidateSet('cpu', 'cuda')][string]$DenseBackend = 'cpu'
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.cache/uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.tools/python'
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ first.'
}
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    uv venv --python 3.12 .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed.' }
}
uv pip install --python .venv/Scripts/python.exe -r requirements.lock
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
if ($LASTEXITCODE -ne 0) { throw 'Project installation failed.' }
& .venv/Scripts/python.exe -m reconstruction install-engine --variant $DenseBackend
if ($LASTEXITCODE -ne 0) { throw 'OpenMVS installation failed.' }
Write-Host 'Ready. Run .\scripts\reconstruct.ps1 doctor --backend auto'
