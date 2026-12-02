# -*- mode: python ; coding: utf-8 -*-
"""Latent Lab PyInstaller --onedir 打包配置。"""

from __future__ import annotations

import os
from pathlib import Path

SPEC_DIR = Path(SPECPATH).resolve()
PROJECT_ROOT = SPEC_DIR.parent

datas: list[tuple[str, str]] = []
web_dir = PROJECT_ROOT / "latentlab" / "web"
if web_dir.is_dir():
    datas.append((str(web_dir), os.path.join("latentlab", "web")))

logo_svg = PROJECT_ROOT / "assets" / "logo.svg"
if logo_svg.is_file():
    datas.append((str(logo_svg), "assets"))

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "latentlab.trainer",
    "latentlab.probe",
    "latentlab.sweep",
    "latentlab.archive",
]

excludes = [
    "pytest",
    "_pytest",
    "tests",
]

console_mode = os.environ.get("LATENTLAB_CONSOLE", "0") == "1"

a = Analysis(
    [str(SPEC_DIR / "pyinstaller_entry.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LatentLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=console_mode,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="LatentLab",
)
