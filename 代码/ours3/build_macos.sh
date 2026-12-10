#!/usr/bin/env bash
# 在 macOS 上打「免安装」应用（Windows 不能交叉编译，必须在 Mac 上运行本脚本）
# 产物：dist/玻璃反射去除Demo.app
#
# 用法：
#   chmod +x build_macos.sh
#   ./build_macos.sh
#
# 说明：
# 1) Apple Silicon 与 Intel 需要各打一次（onnxruntime 的 wheel 是分架构的）；
# 2) 建议用 python.org 的 Python 3.10/3.11（自带 Tk），Homebrew 的 Python 需要先 brew install python-tk；
# 3) 未签名的 .app 首次打开会被 Gatekeeper 拦，右键“打开”，或执行：
#      xattr -dr com.apple.quarantine "dist/玻璃反射去除Demo.app"

set -e
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
echo "使用解释器：$($PY -V)"

if [ ! -f "model_v5c.onnx" ]; then
  echo "缺少 model_v5c.onnx（需要先在训练环境导出，或从项目里拷贝）"
  exit 1
fi

$PY -m venv .venv_mac
source .venv_mac/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy opencv-contrib-python pillow onnxruntime pyinstaller customtkinter

# 注意：macOS 上 --add-data 的分隔符是冒号，不是分号
pyinstaller --noconfirm --clean --windowed \
  --name "玻璃反射去除Demo" \
  --add-data "model_v5c.onnx:." \
  --collect-all onnxruntime \
  --collect-all customtkinter \
  --osx-bundle-identifier "edu.course.reflectiondemo" \
  app_portable.py

echo
echo "打包完成：dist/玻璃反射去除Demo.app"
echo "双击即可运行；若被 Gatekeeper 拦截，请右键→打开。"
