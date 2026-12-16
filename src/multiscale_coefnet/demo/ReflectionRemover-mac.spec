# -*- mode: python ; coding: utf-8 -*-
"""macOS 打包配置（必须在 Mac 上执行，Windows 无法交叉编译）

用法（在 src/multiscale_coefnet/demo 下）：
    ./build_macos.sh
产物：dist/玻璃反射去除Demo.app（脚本会把 ReflectionRemover.app 改名）

与 Windows 版 spec 的差别：
- 不需要手工塞 tcl/tk：macOS 上 python.org 版 Python 的 tkinter 能被 PyInstaller 自动收集；
- 不打包任何 .dll；
- 用 BUNDLE 生成 .app。名字保持 ASCII，改名交给脚本做，避免个别环境对中文路径处理异常。
"""
from PyInstaller.utils.hooks import collect_all

datas = [('model_v5c.onnx', '.'), ('splash.jpg', '.')]
binaries = []
hiddenimports = []

for _pkg in ('onnxruntime', 'customtkinter'):
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hiddenimports += _h


a = Analysis(
    ['app_portable.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ReflectionRemover',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='ReflectionRemover',
)

app = BUNDLE(
    coll,
    name='ReflectionRemover.app',
    icon=None,
    bundle_identifier='edu.course.reflectiondemo',
)
