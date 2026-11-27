# One command on a Windows GPU machine: environment (first time only), model check, benchmark, report, results zip.
#   powershell -ExecutionPolicy Bypass -File scripts\cluster_run.ps1 -Tag final -Preset full
# Further arguments go to run_benchmark.py, e.g. ... -Tag probe -Preset smoke --models tivit ttm
# -Xai additionally computes explanations afterwards (run_xai.py).
param([string]$Tag = (Get-Date -Format "yyyyMMdd_HHmm"), [string]$Preset = "full", [string]$Device = "cuda", [switch]$Xai)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $env:PRESET = $Preset
    & powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1
}
git lfs version *> $null
if ($LASTEXITCODE -eq 0) { git lfs pull }
& $python run_benchmark.py --preset $Preset --device $Device --tag $Tag @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Xai) { & $python run_xai.py --tag $Tag --device $Device }
Write-Output "Ergebnisse (ohne Gewichte): outputs\benchmark\${Tag}_ergebnisse.zip"
