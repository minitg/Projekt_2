# One-time environment for a Windows GPU machine. Usage (PowerShell, in the repository root):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1
# Wheel matching the driver (`nvidia-smi`): $env:TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu126"
# Models to pre-download: $env:PRESET = "full" (default) / "standard" / "smoke"
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$index = if ($env:TORCH_INDEX_URL) { $env:TORCH_INDEX_URL } else { "https://download.pytorch.org/whl/cu128" }
$preset = if ($env:PRESET) { $env:PRESET } else { "full" }

py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install torch --index-url $index
& $python -m pip install -r requirements-benchmark.txt
# granite-tsfm pins torch<2.12 and scikit-learn<1.8, which are not needed for the TTM model code.
& $python -m pip install --no-deps granite-tsfm==0.3.12

git lfs version *> $null
if ($LASTEXITCODE -eq 0) {
    git lfs install --local
    git lfs pull
} else {
    Write-Output "git-lfs not installed: downloading and converting the CLIP checkpoint instead"
    & $python scripts\download_clip_checkpoint.py
}

& $python run_benchmark.py --stages download data --preset $preset
& $python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
Write-Output "Next: powershell -ExecutionPolicy Bypass -File scripts\cluster_run.ps1 -Tag probe -Preset smoke"
