# Environment for a Windows GPU machine. Usage (PowerShell, in the repository root):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1
# Pick the torch wheel that matches the driver (`nvidia-smi` prints the supported CUDA version):
#   $env:TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu126"; powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_env.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$index = if ($env:TORCH_INDEX_URL) { $env:TORCH_INDEX_URL } else { "https://download.pytorch.org/whl/cu128" }

py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install torch --index-url $index
& $python -m pip install -r requirements-benchmark.txt
# granite-tsfm pins torch<2.12 and scikit-learn<1.8, which are not needed for the TTM model code.
& $python -m pip install --no-deps granite-tsfm==0.3.12

git lfs install
git lfs pull
& $python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
Write-Output "Next: .\.venv\Scripts\python.exe run_benchmark.py --stages check --device cuda"
