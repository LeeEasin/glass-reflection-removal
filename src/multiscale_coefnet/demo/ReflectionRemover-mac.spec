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

# datas：模型与启动海报直接放进 .app 的资源根目录，应用启动时从 base_dir()（_MEIPASS）读取。
datas = [('model_v5c.onnx', '.'), ('splash.jpg', '.')]
binaries = []
hiddenimports = []

# 循环收集 onnxruntime 与 customtkinter 的全部二进制、数据与隐式导入；mac 版本无需手工补 Tcl/Tk（python.org 版 Python 可被 PyInstaller 自动收集）。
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
    # noarchive=False：字节码打进 PYZ；optimize=0 不做额外优化，便于定位问题。
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# EXE：生成 Mach-O 可执行入口（exclude_binaries=True 由 COLLECT 收集成 .app 内容目录）。upx=False：macOS 下不使用 UPX 压缩（易触发签名/加载问题）。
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

# COLLECT：汇总二进制与资源到 .app 的 Contents 目录（内部名用 ASCII 的 ReflectionRemover，改名交给 build_macos.sh）。
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='ReflectionRemover',
)

# BUNDLE：把 COLLECT 的结果包成 macOS 应用包；bundle_identifier 为课程演示用的固定标识，icon=None 使用默认图标。
app = BUNDLE(
    coll,
    name='ReflectionRemover.app',
    icon=None,
    bundle_identifier='edu.course.reflectiondemo',
)
