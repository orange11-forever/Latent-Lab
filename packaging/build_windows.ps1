# Latent Lab Windows x64 免安装便携包构建脚本
param([string]$Python = "python")
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    Write-Host "==> [1/4] 构建前端静态资源 (frontend -> latentlab/web)..." -ForegroundColor Cyan
    Push-Location "frontend"
    try {
        if (Test-Path "package-lock.json") {
            npm.cmd ci
        } else {
            npm.cmd install
        }
        if ($LASTEXITCODE -ne 0) { throw "npm dependencies failed" }
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "UI build failed" }
    } finally {
        Pop-Location
    }

    if (-not (Test-Path "latentlab\web\index.html")) {
        throw "前端构建产物缺失：未找到 latentlab\web\index.html"
    }

    Write-Host "==> [2/4] 使用 PyInstaller 构建 LatentLab (--onedir)..." -ForegroundColor Cyan
    $OutputRoot = Join-Path $RepoRoot "dist"
    # A previously opened portable bundle keeps its workspace next to the EXE.
    # Never pass that directory to PyInstaller's --noconfirm cleanup.
    if (Test-Path -LiteralPath (Join-Path $OutputRoot "LatentLab\data")) {
        $OutputRoot = Join-Path $OutputRoot ("build-" + [guid]::NewGuid().ToString("N"))
        Write-Host "保留原便携版实验数据，本次输出至 $OutputRoot"
    }
    & $Python -m PyInstaller --noconfirm --clean --distpath $OutputRoot "packaging\latentlab.spec"

    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
    $DistDir = Join-Path $OutputRoot "LatentLab"
    if (-not (Test-Path (Join-Path $DistDir "LatentLab.exe"))) {
        throw "PyInstaller 构建失败：未生成 dist\LatentLab\LatentLab.exe"
    }

    Write-Host "==> [3/4] 验证启动、训练、探针与重开回放..." -ForegroundColor Cyan
    & $Python "packaging/smoke_windows.py" --exe (Join-Path $DistDir "LatentLab.exe")
    if ($LASTEXITCODE -ne 0) { throw "Portable smoke test failed" }
    Copy-Item "packaging/PORTABLE.md" -Destination (Join-Path $DistDir "README.md") -Force

    Write-Host "==> [4/4] 压缩生成便携归档包 dist\LatentLab-Windows-x64.zip..." -ForegroundColor Cyan
    $ZipPath = Join-Path $OutputRoot "LatentLab-Windows-x64.zip"
    Compress-Archive -LiteralPath $DistDir -DestinationPath $ZipPath -Force
    Write-Host "构建完成：$ZipPath" -ForegroundColor Green
} finally {
    Pop-Location
}
