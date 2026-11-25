$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

# Keep the environment, package caches, model caches and temporary files on
# the same drive as this checkout instead of filling the Windows system drive.
$env:UV_CACHE_DIR = Join-Path $PWD ".cache\uv"
$env:UV_LINK_MODE = "copy"
$env:PIP_CACHE_DIR = Join-Path $PWD ".cache\pip"
$env:TORCH_HOME = Join-Path $PWD ".cache\torch"
$env:XDG_CACHE_HOME = Join-Path $PWD ".cache"
$env:YOLO_CONFIG_DIR = Join-Path $PWD ".runtime\ultralytics"
$env:MPLCONFIGDIR = Join-Path $PWD ".runtime\matplotlib"
$env:TEMP = Join-Path $PWD ".cache\tmp"
$env:TMP = $env:TEMP
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force $env:UV_CACHE_DIR, $env:PIP_CACHE_DIR, $env:TORCH_HOME, $env:YOLO_CONFIG_DIR, $env:MPLCONFIGDIR, $env:TEMP | Out-Null

if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv venv --python 3.11 --seed .venv
        if ($LASTEXITCODE -ne 0) { throw "uv failed to create the virtualenv" }
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw "py failed to create the virtualenv" }
    } else {
        & python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw "python failed to create the virtualenv" }
    }
}

if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    throw "Could not create a Python 3.11 virtualenv. Install Python 3.10/3.11 or uv."
}
if (-not (Test-Path .\.venv\Lib\site-packages\pip)) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "The virtualenv has no pip. Install uv or recreate .venv with python -m venv."
    }
    & uv pip install --python .\.venv\Scripts\python.exe pip setuptools wheel
    if ($LASTEXITCODE -ne 0) { throw "Could not seed pip into the virtualenv" }
}
$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$torchChannel = if ($hasNvidia) { "cu128" } else { "cpu" }
Write-Host "Testing package mirrors..."
$mirrorResult = & .\.venv\Scripts\python.exe scripts\select_mirrors.py --torch-channel $torchChannel
if ($LASTEXITCODE -eq 0) {
    $mirrors = $mirrorResult | ConvertFrom-Json
    $pypiIndex = $mirrors.pypi.url
    $torchIndex = $mirrors.torch.url
    Write-Host "Selected PyPI mirror: $($mirrors.pypi.name) ($($mirrors.pypi.seconds)s)"
    Write-Host "Selected PyTorch mirror: $($mirrors.torch.name) ($($mirrors.torch.seconds)s)"
} else {
    $pypiIndex = "https://pypi.org/simple"
    $torchIndex = "https://download.pytorch.org/whl/$torchChannel"
    Write-Host "Mirror test failed; using official sources."
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip -i $pypiIndex
if ($LASTEXITCODE -ne 0) { throw "Could not upgrade pip" }
if ($hasNvidia) {
    Write-Host "NVIDIA GPU detected; installing the CUDA 12.8 PyTorch wheels..."
    $torchWheel = Join-Path $PWD ".cache\wheels\torch-2.7.1+cu128-cp311-cp311-win_amd64.whl"
    $torchSha256 = "138c66dcd0ed2f07aafba3ed8b7958e2bed893694990e0b4b55b6b2b4a336aa6"
    if ((Test-Path $torchWheel) -and ((Get-FileHash $torchWheel -Algorithm SHA256).Hash.ToLower() -eq $torchSha256)) {
        Write-Host "Using verified PyTorch wheel from the local installation cache."
        & .\.venv\Scripts\python.exe -m pip install $torchWheel "torchvision==0.22.1+cu128" --index-url $torchIndex
    } else {
        & .\.venv\Scripts\python.exe -m pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" --index-url $torchIndex
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not install CUDA PyTorch" }
} else {
    Write-Host "No NVIDIA GPU detected; installing CPU-only PyTorch wheels..."
    & .\.venv\Scripts\python.exe -m pip install "torch==2.7.1" "torchvision==0.22.1" --index-url $torchIndex
    if ($LASTEXITCODE -ne 0) { throw "Could not install CPU PyTorch" }
}
& .\.venv\Scripts\python.exe -m pip install -r requirements-core.txt -i $pypiIndex
if ($LASTEXITCODE -ne 0) { throw "Could not install core project dependencies" }
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt -i $pypiIndex --extra-index-url $torchIndex
if ($LASTEXITCODE -ne 0) { throw "Could not install project dependencies" }
New-Item -ItemType Directory -Force videos, outputs, templates, weights | Out-Null
& .\.venv\Scripts\python.exe scripts\download_models.py
if ($LASTEXITCODE -ne 0) { throw "Could not download model weights" }
& .\.venv\Scripts\python.exe scripts\verify_install.py
if ($LASTEXITCODE -ne 0) { throw "Installation verification failed" }
Write-Host "Setup complete. Run scripts\run_windows.ps1 to start the app."
