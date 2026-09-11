$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path $python)) {
    throw 'Run .\scripts\setup.ps1 first.'
}
& $python -m reconstruction @args
exit $LASTEXITCODE
