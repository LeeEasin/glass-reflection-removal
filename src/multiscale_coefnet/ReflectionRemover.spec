# -*- mode: python ; coding: utf-8 -*-
"""文件夹模式（onedir）打包：启动无需解压，双击后约 1 秒即可显示启动海报。"""
from PyInstaller.utils.hooks import collect_all

# 本项目用 conda 环境里的 Tcl/Tk（tkinter 来自 D:/conda_envs/picture_process），
# PyInstaller 自动收集不到，必须显式打包，否则窗口版程序启动报 "Can't find a usable init.tcl"
_CONDA = 'D:/conda_envs/picture_process'

datas = [('model_v5c.onnx', '.'), ('splash.jpg', '.'),
         (_CONDA + '/Library/lib/tcl8.6', 'tcl8.6'),
         (_CONDA + '/Library/lib/tk8.6', 'tk8.6')]
binaries = [('D:/conda_envs/picture_process/Library/bin/expat.dll', '.'),
            ('D:/conda_envs/picture_process/Library/bin/libexpat.dll', '.'),
            (_CONDA + '/Library/bin/tcl86t.dll', '.'),
            (_CONDA + '/Library/bin/tk86t.dll', '.'),
            (_CONDA + '/Library/bin/zlib.dll', '.')]
hiddenimports = []
tmp_ret = collect_all('onnxruntime')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('customtkinter')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['app_portable.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # onnxruntime.tools.pytorch_export_* 会把 torch / transformers 整条依赖拖进来，
    # 本程序只用 onnxruntime 推理，不需要这些训练期工具，显式排除以控制包体积。
    excludes=['torch', 'torchvision', 'torchaudio', 'transformers', 'datasets',
              'bitsandbytes', 'llvmlite', 'pyarrow', 'scipy', 'sklearn', 'pandas',
              'matplotlib', 'IPython', 'jupyter', 'onnxruntime.tools'],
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
    upx=True,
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
    upx=True,
    upx_exclude=[],
    name='ReflectionRemover',
)
