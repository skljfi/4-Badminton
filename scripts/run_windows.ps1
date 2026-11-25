$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$env:UV_CACHE_DIR = Join-Path $PWD ".cache\uv"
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
    throw "Virtualenv not found. Run scripts\setup_windows.ps1 first."
}
$hostAddress = if ($env:HOST) { $env:HOST } else { "127.0.0.1" }
$port = if ($env:PORT) { $env:PORT } else { "5050" }
& .\.venv\Scripts\python.exe app.py --host $hostAddress --port $port
