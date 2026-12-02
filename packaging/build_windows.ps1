# Latent Lab Windows x64 免安装便携包构建脚本
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    Write-Host "==> [1/4] 构建前端静态资源 (frontend -> latentlab/web)..." -ForegroundColor Cyan
    Push-Location "frontend"
    try {
        if (Test-Path "package-lock.json") {
            npm ci
        } else {
            npm install
        }
        npm run build
    } finally {
        Pop-Location
    }

    if (-not (Test-Path "latentlab\web\index.html")) {
        throw "前端构建产物缺失：未找到 latentlab\web\index.html"
    }

    Write-Host "==> [2/4] 使用 PyInstaller 构建 LatentLab (--onedir)..." -ForegroundColor Cyan
    python -m PyInstaller --noconfirm --clean "packaging\latentlab.spec"

    $DistDir = Join-Path $RepoRoot "dist\LatentLab"
    if (-not (Test-Path (Join-Path $DistDir "LatentLab.exe"))) {
        throw "PyInstaller 构建失败：未生成 dist\LatentLab\LatentLab.exe"
    }

    Write-Host "==> [3/4] 附带说明文档与启动脚本..." -ForegroundColor Cyan
    if (Test-Path "README.md") {
        Copy-Item "README.md" -Destination $DistDir -Force
    }
    Get-ChildItem -Path $RepoRoot -Filter "start_latent_lab*" -File -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item $_.FullName -Destination $DistDir -Force
    }

    Write-Host "==> [4/4] 压缩生成便携归档包 dist\LatentLab-Windows-x64.zip..." -ForegroundColor Cyan
    $ZipPath = Join-Path $RepoRoot "dist\LatentLab-Windows-x64.zip"
    if (Test-Path $ZipPath) {
        Remove-Item $ZipPath -Force
    }
    Compress-Archive -Path $DistDir -DestinationPath $ZipPath -Force
    Write-Host "构建完成：$ZipPath" -ForegroundColor Green
} finally {
    Pop-Location
}
