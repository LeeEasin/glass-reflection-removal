# -*- mode: python ; coding: utf-8 -*-
"""文件夹模式（onedir）打包：启动无需解压，双击后约 1 秒即可显示启动海报。"""
from PyInstaller.utils.hooks import collect_all

# 本项目用 conda 环境里的 Tcl/Tk（tkinter 来自 D:/conda_envs/picture_process），
# PyInstaller 自动收集不到，必须显式打包，否则窗口版程序启动报 "Can't find a usable init.tcl"
_CONDA = 'D:/conda_envs/picture_process'

# datas（原样打包的资源文件）：每项为 (源路径, 打包后相对 _internal 的目录)
#   - model_v5c.onnx / splash.jpg 放在根目录，供 base_dir() 直接找到；
#   - tcl8.6 / tk8.6 为 conda 环境里的 Tk 脚本库，窗口初始化必需。
datas = [('model_v5c.onnx', '.'), ('splash.jpg', '.'),
         (_CONDA + '/Library/lib/tcl8.6', 'tcl8.6'),
         (_CONDA + '/Library/lib/tk8.6', 'tk8.6')]
# binaries（需要随包复制的动态库）：
#   - expat.dll / libexpat.dll 供 Tcl/Tk 解析 XML 用；
#   - tcl86t.dll / tk86t.dll / zlib.dll 为 Tk 运行时与压缩库。
binaries = [('D:/conda_envs/picture_process/Library/bin/expat.dll', '.'),
            ('D:/conda_envs/picture_process/Library/bin/libexpat.dll', '.'),
            (_CONDA + '/Library/bin/tcl86t.dll', '.'),
            (_CONDA + '/Library/bin/tk86t.dll', '.'),
            (_CONDA + '/Library/bin/zlib.dll', '.')]
# hiddenimports：显式列出运行期动态导入的模块，避免 PyInstaller 静态分析漏掉。
hiddenimports = []
# collect_all 把包的二进制、数据文件与隐式导入一次性收集（onnxruntime 的 native 运行库必须整包带上）。
tmp_ret = collect_all('onnxruntime')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
# customtkinter 的主题 JSON 与字体资源需要一并收集，否则界面样式丢失或启动报错。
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
    # excludes：本程序只用 onnxruntime 推理，不导入训练框架；显式排除可避免把 torch/transformers 等大依赖误打进来（否则包体会从约 0.4 GB 膨胀到数 GB）。
    excludes=['torch', 'torchvision', 'torchaudio', 'transformers', 'datasets',
              'bitsandbytes', 'llvmlite', 'pyarrow', 'scipy', 'sklearn', 'pandas',
              'matplotlib', 'IPython', 'jupyter', 'onnxruntime.tools'],
    # noarchive=False：Python 字节码压入 PYZ 归档；optimize=0 保留完整断言与调试信息。
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# EXE：生成可执行入口；exclude_binaries=True 表示依赖文件不塞进 exe，而是由下面的 COLLECT 收集成文件夹。console=False 关闭黑色控制台窗口。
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

# COLLECT：把 exe、所有二进制与数据文件组装到 dist/ReflectionRemover/ 文件夹（onedir 模式，启动无需解压）。
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='ReflectionRemover',
)
