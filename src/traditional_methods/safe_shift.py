# -*- coding: utf-8 -*-
"""
保底档：保证在 OpenRR-5k val_300 上不劣于输入基线。

原理（全部来自前面的探针实验）：
  1. 不做"按 V̂ 减面纱"——探针证明 V̂ 和真实反射是负相关（-0.579），
     在无反射的图上 V̂ 反而最大（85 vs 40），减它就是给亮图压暗。
  2. 只做一个极小的全局亮度校正 O = I - c，c 取 0 或 1.0。
     oracle 实验显示"减对了就赢、且 0 张变差"，问题是不知道 c 该多大。
  3. 用一个 6 特征的线性回归，从输入图预测 c，只在预测值 > 2.0 时动手。
     幅度固定 1.0（不直接用预测值，避免预测误差放大成过减）。

用法：
  python safe_shift.py --fit     # 在训练集上拟合，保存系数到 weights/c_model.npz
  python safe_shift.py --eval    # 在 val_300 上评测，和输入基线对比
"""
# ----------------------------------------------------------------------------
# 模块结构：
#   features(I)      6 维全局特征：亮度均值、亮度标准差、暗通道 p5、暗通道均值、
#                    饱和度均值、平均梯度（顺序固定，训练/推理必须一致）。
#   fit()            训练集随机抽 N_FIT=600 张，拟合岭回归 c = mean(I)-mean(T)，
#                    特征标准化后闭式求解，系数存 weights/c_model.npz（mu/sd/w/b）。
#   predict_c(I)     读 NPZ 预测该图适合整体平移的灰阶数 c。
#   safe_process(I)  若 c>THRESH(2.0) 则整图减固定 AMOUNT=1.0 灰阶，否则原样返回；
#                    ret_info=True 时多返回 {c_pred, acted}。
#   evaluate()       val_300 全量评测（四周裁 CROP=4），打印并写 结果/审计/safe_shift_eval.txt。
# 依赖：numpy / cv2 与同目录 weights/c_model.npz；不依赖 coefnet 网络或 torch。
# 适用场景：传统方法管线的兜底分支——保证结果不劣于输入基线（依据：按 V̂ 减面纱
#   与真实反射负相关，全局小幅平移是唯一无副作用的操作）。
# ----------------------------------------------------------------------------
import os
import argparse
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT_DIR = r"D:\数字图像处理大作业\反射去除\结果\审计"
NPZ = os.path.join(HERE, "weights", "c_model.npz")

CROP = 4          # 官方评测协议：四周裁 4 像素
THRESH = 2.0      # 预测 c 超过这个值才动手
AMOUNT = 1.0      # 动手时固定减多少灰阶
N_FIT = 600       # 拟合用的训练集张数

_model = None


def imread_cn(p):
    """中文路径安全读图"""
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def psnr(sse, n):
    if sse <= 1e-9:
        return 99.0
    return 10.0 * np.log10(255.0 * 255.0 * n / sse)


# 提取 6 维全局特征（输入 BGR uint8）：[亮度均值, 亮度标准差, 暗通道 p5, 暗通道均值, 饱和度均值, 平均梯度]，返回 float64 向量。
def features(I):
    """6 个只用输入图就能算的全局统计量（和探针保持完全一致）"""
    g = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(I, cv2.COLOR_BGR2HSV).astype(np.float32)
    dark = cv2.erode(I.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.array([
        g.mean(),                                   # 亮度
        g.std(),                                    # 对比度
        float(np.percentile(dark, 5)),              # 暗通道低分位
        float(dark.mean()),                         # 暗通道均值
        float(hsv[:, :, 1].mean()),                 # 饱和度
        float(np.sqrt(gx * gx + gy * gy).mean()),   # 平均梯度
    ], dtype=np.float64)


# 训练集上拟合保底档回归：随机抽 600 张，按官方协议裁边 4px，标准化后用岭回归(λ=1)闭式解求 w、b 并存到 weights/c_model.npz；打印训练内相关与 MAE。
def fit():
    """在训练集上拟合 c = mean(I) - mean(T)"""
    files = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(2026)
    pick = rng.choice(len(files), size=min(N_FIT, len(files)), replace=False)
    X, y = [], []
    for i in sorted(pick):
        I = imread_cn(os.path.join(TIN, files[i]))
        T = imread_cn(os.path.join(TGT, files[i]))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        X.append(features(I))
        y.append(float(I.astype(np.float64).mean() - T.astype(np.float64).mean()))
    X, y = np.array(X), np.array(y)

    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Xn = (X - mu) / sd
    lam = 1.0
    A = Xn.T @ Xn + lam * np.eye(Xn.shape[1])
    w = np.linalg.solve(A, Xn.T @ y)
    b = float(y.mean() - (Xn @ w).mean())

    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez(NPZ, mu=mu, sd=sd, w=w, b=b)
    pred = Xn @ w + b
    print(f"拟合完成：训练 {len(y)} 张，c 均值 {y.mean():.2f}")
    print(f"训练集内相关 {np.corrcoef(pred, y)[0, 1]:.3f}，MAE {np.abs(pred - y).mean():.2f}")
    print(f"系数已保存到 {NPZ}")


# 懒加载 NPZ 系数 (mu, sd, w, b)，缓存到模块级 _model。
def _load():
    global _model
    if _model is None:
        d = np.load(NPZ)
        _model = (d["mu"], d["sd"], d["w"], float(d["b"]))
    return _model


# 预测该图应整体平移的灰阶数 c（float）。
def predict_c(I):
    """预测这张图该减多少灰阶"""
    mu, sd, w, b = _load()
    return float(((features(I) - mu) / sd) @ w + b)


# 保底处理：c>2.0 时整图减 1.0 灰阶并置 acted=1，否则原样复制并 acted=0；返回 uint8 图（可选附带信息字典）。
def safe_process(I, ret_info=False):
    """
    保底处理：要么原样返回，要么整体减 AMOUNT 灰阶。
    绝不调用 V̂ / l0 / 去雾，所以不会出现"越处理越差"的情况。
    """
    c = predict_c(I)
    if c > THRESH:
        O = np.clip(I.astype(np.float32) - AMOUNT, 0, 255).astype(np.uint8)
        act = 1
    else:
        O = I.copy()
        act = 0
    if ret_info:
        return O, {"c_pred": c, "acted": act}
    return O


# 在 val_300 上逐张清理并计算输入基线/保底输出的 PSNR 与差值，打印整体与强/弱档（基线<24dB 为强档）统计，并写入审计文件。
def evaluate():
    """在 val_300 全量上评测，输出与基线的对比"""
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_list, new_list = [], []
    acted = 0
    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        O = safe_process(I)
        n = I.size
        base_list.append(psnr(float(((I.astype(np.float64) - T) ** 2).sum()), n))
        new_list.append(psnr(float(((O.astype(np.float64) - T) ** 2).sum()), n))
        if int(np.abs(O.astype(np.int16) - I.astype(np.int16)).max()) > 0:
            acted += 1

    base = np.array(base_list)
    new = np.array(new_list)
    d = new - base
    print("=" * 70)
    print("保底档 val_300 评测（四周裁 4 像素，全通道 PSNR）")
    print("=" * 70)
    print(f"样本数        : {len(base)}")
    print(f"输入基线      : {base.mean():.3f} dB")
    print(f"保底档输出    : {new.mean():.3f} dB")
    print(f"增益          : {d.mean():+.3f} dB")
    print(f"处理张数      : {acted} / {len(base)}")
    print(f"提升/持平/变差: {int((d > 0.01).sum())} / {int((np.abs(d) <= 0.01).sum())} / {int((d < -0.01).sum())}")
    strong = base < 24
    print(f"强档（{int(strong.sum())} 张）: {d[strong].mean():+.3f} dB")
    print(f"弱档（{int((~strong).sum())} 张）: {d[~strong].mean():+.3f} dB")

    with open(os.path.join(OUT_DIR, "safe_shift_eval.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"输入基线 {base.mean():.3f}\n保底档 {new.mean():.3f}\n增益 {d.mean():+.3f}\n"
                 f"处理张数 {acted}/{len(base)}\n")
    print(f"\n结果已写入 {os.path.join(OUT_DIR, 'safe_shift_eval.txt')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.fit:
        fit()
    if a.eval:
        evaluate()
    if not a.fit and not a.eval:
        ap.print_help()