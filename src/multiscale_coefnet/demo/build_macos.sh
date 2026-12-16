#!/usr/bin/env bash
# 在 macOS 上把 Demo 打成「免安装」的 .app
# Windows 不能交叉编译，必须在一台 Mac 上运行本脚本。
#
# 用法：
#   chmod +x build_macos.sh
#   ./build_macos.sh            # 默认用 python3
#   PYTHON=python3.11 ./build_macos.sh
#
# 产物：
#   dist/玻璃反射去除Demo.app            双击即用
#   dist/玻璃反射去除Demo-macOS.zip      发人用的压缩包（保留权限）
#
# 说明：
# 1) Apple Silicon 与 Intel 的依赖 wheel 不同，需在对应架构的机器上各打一次（或跑 GitHub Actions 矩阵）；
# 2) 建议用 python.org 官方版 Python 3.10~3.12（自带 tkinter）；Homebrew 版需先 brew install python-tk；
# 3) 未签名的 .app 首次打开会被 Gatekeeper 拦：右键→打开，或
#      xattr -dr com.apple.quarantine "dist/玻璃反射去除Demo.app"

# 脚本约定：任何一步失败立即退出；并先切换到脚本所在目录（保证相对路径以 demo/ 为基准）。
set -e
cd "$(dirname "$0")"

# 解释器选择：默认 python3，可通过环境变量 PYTHON 覆盖（如 PYTHON=python3.11 ./build_macos.sh）。
PY=${PYTHON:-python3}

echo "使用解释器：$($PY -V 2>&1)"
# 检查 Python 版本 ≥3.10（PyInstaller/依赖要求），并确认 tkinter 可用；任何一项不满足直接给出中文提示。
$PY -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
  echo "需要 Python 3.10 或更高版本"; exit 1;
}
$PY -c 'import tkinter' 2>/dev/null || {
  echo "当前 Python 缺少 tkinter，请安装 python.org 官方版 Python 3"; exit 1;
}

if [ ! -f "model_v5c.onnx" ]; then
  echo "缺少 model_v5c.onnx"; exit 1
fi

echo
echo "== 1/3 准备打包环境 =="
# 打包环境：在当前目录建独立虚拟环境 .venv_mac 并激活，避免污染系统 Python；随后 pip 安装依赖（customtkinter/onnxruntime/opencv-contrib/pillow/pyinstaller）。
$PY -m venv .venv_mac
# shellcheck disable=SC1091
source .venv_mac/bin/activate
python -m pip install --upgrade pip
python -m pip install "customtkinter>=5.2.2" "pillow>=10" "numpy>=1.24,<3" \
  "opencv-contrib-python>=4.8,<5" "onnxruntime>=1.17" "pyinstaller>=6.0"

echo
echo "== 2/3 打包 .app =="
# 调用 mac 版 spec：清理旧缓存重新打包，产物为 dist/ReflectionRemover.app。
pyinstaller --noconfirm --clean ReflectionRemover-mac.spec

echo
echo "== 3/3 改名并压缩 =="
rm -rf "dist/玻璃反射去除Demo.app" "dist/玻璃反射去除Demo-macOS.zip"
# 改名：spec 内部保持 ASCII 名称，最后统一改成中文应用名；ditto 打包可保留可执行权限与资源分支。
mv "dist/ReflectionRemover.app" "dist/玻璃反射去除Demo.app"
# ditto 会保留可执行权限与资源分支，适合分发 .app
ditto -c -k --keepParent "dist/玻璃反射去除Demo.app" "dist/玻璃反射去除Demo-macOS.zip"

echo
echo "完成："
echo "  应用：dist/玻璃反射去除Demo.app"
echo "  压缩包：dist/玻璃反射去除Demo-macOS.zip"
echo "双击即可运行；若被 Gatekeeper 拦截，请右键→打开。"
