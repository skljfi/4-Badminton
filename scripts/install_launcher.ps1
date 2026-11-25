param(
    [string]$InstallParent,
    [switch]$NonInteractive,
    [string]$SeedCacheDirectory,
    [string]$SeedModelsDirectory
)

$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Windows.Forms
$source = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path.TrimEnd('\')
$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$mode = if ($hasNvidia) { "NVIDIA GPU (CUDA 12.8)" } else { "CPU" }
$requiredGB = if ($hasNvidia) { 12 } else { 4 }
$recommendedGB = if ($hasNvidia) { 20 } else { 10 }

if (-not $NonInteractive) {
    [System.Windows.Forms.MessageBox]::Show(
        "Compute mode: $mode`nEstimated installation space: $requiredGB GB`nRecommended free space: $recommendedGB GB`n`nVideos and analysis outputs require additional space.",
        "Good Badminton - Installation Size",
        [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Information
    ) | Out-Null
}

while ($true) {
    if ($InstallParent) {
        $parent = $InstallParent.TrimEnd('\')
    } else {
        $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
        $dialog.Description = "Select the parent folder. Good-Badminton will be installed inside it."
        $dialog.ShowNewFolderButton = $true
        if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
            Write-Host "Installation cancelled."
            exit 2
        }
        $parent = $dialog.SelectedPath.TrimEnd('\')
    }

    $target = Join-Path $parent "Good-Badminton"
    $root = [System.IO.Path]::GetPathRoot($target)
    try {
        $drive = New-Object System.IO.DriveInfo($root)
        $freeGB = [math]::Round($drive.AvailableFreeSpace / 1GB, 1)
    } catch {
        $freeGB = 0
    }

    if ($freeGB -lt $requiredGB) {
        if ($NonInteractive) { throw "Not enough free space: $freeGB GB available, $requiredGB GB required." }
        [System.Windows.Forms.MessageBox]::Show(
            "Not enough free space.`n`nSelected: $target`nAvailable: $freeGB GB`nRequired: $requiredGB GB",
            "Choose Another Location",
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error
        ) | Out-Null
        continue
    }

    $spaceWarning = if ($freeGB -lt $recommendedGB) { "`nWarning: less than the recommended $recommendedGB GB is available." } else { "" }
    $answer = if ($NonInteractive) { [System.Windows.Forms.DialogResult]::Yes } else {
        [System.Windows.Forms.MessageBox]::Show(
            "Install to:`n$target`n`nCompute mode: $mode`nEstimated install: $requiredGB GB`nAvailable: $freeGB GB$spaceWarning`n`nContinue?",
            "Confirm Installation Location",
            [System.Windows.Forms.MessageBoxButtons]::YesNo,
            [System.Windows.Forms.MessageBoxIcon]::Question
        )
    }
    if ($answer -eq [System.Windows.Forms.DialogResult]::Yes) { break }
}

if ($target.StartsWith($source + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "The install directory cannot be inside the source directory. Select its parent or another drive."
}

if (-not [string]::Equals($source, $target, [System.StringComparison]::OrdinalIgnoreCase)) {
    Write-Host "Installing application files to: $target"
    New-Item -ItemType Directory -Force $target | Out-Null
    $excludedDirectories = @(
        (Join-Path $source '.git'), (Join-Path $source '.venv'),
        (Join-Path $source '.cache'), (Join-Path $source '.runtime'),
        (Join-Path $source 'outputs'), (Join-Path $source 'videos'),
        (Join-Path $source 'weights'), (Join-Path $source '__pycache__')
    )
    $arguments = @($source, $target, '/E', '/R:2', '/W:2', '/NFL', '/NDL', '/NJH', '/NJS',
                   '/XF', '*.mp4', '*.mov', '*.avi', '*.mkv', '*.webm', '*.pt', '*.pth', '*.onnx',
                   '/XD') + $excludedDirectories
    & robocopy @arguments | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Failed to copy application files (robocopy exit $LASTEXITCODE)." }
} else {
    Write-Host "Installing in the current directory: $target"
}

Set-Location $target
New-Item -ItemType Directory -Force videos, outputs, templates, weights | Out-Null
if ($SeedCacheDirectory -and (Test-Path $SeedCacheDirectory)) {
    New-Item -ItemType Directory -Force (Join-Path $target '.cache\wheels') | Out-Null
    Copy-Item (Join-Path $SeedCacheDirectory '*') (Join-Path $target '.cache\wheels') -Force
}
if ($SeedModelsDirectory -and (Test-Path $SeedModelsDirectory)) {
    Copy-Item (Join-Path $SeedModelsDirectory '*') (Join-Path $target 'weights') -Force
}
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $target 'scripts\setup_windows.ps1')
if ($LASTEXITCODE -ne 0) { throw "Environment setup failed." }

$installInfo = @{
    installed_at = (Get-Date).ToString('o')
    directory = $target
} | ConvertTo-Json
$installInfo | Set-Content -Encoding UTF8 (Join-Path $target 'installation.json')

Write-Host "Installation directory: $target"
Write-Host "Run: $target\start.bat"
