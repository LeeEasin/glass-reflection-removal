# -*- coding: utf-8 -*-
"""
探针：不用 GT，用一个"固定的"全局校正参数，能不能稳过基线？

上一轮 probe_global_shift 显示：
  oracle 常数减  全量 +0.740（0 张变差）
  oracle 仿射    全量 +1.040（262 张提升，0 张变差）
而且最优参数极小（c 中位 0.76 灰阶，增益中位 0.996）。

既然参数这么小、这么集中，就试试"固定值"——完全不需要预测器。
用闭式 SSE 代数式（不扫全图），速度快。

同时在训练集上统计 c 的分布，验证固定值是否安全。

结果写入 结果/审计/fixed_affine.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4

CS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
AFF = [(0.99, 0.5), (0.99, 1.0), (0.99, 1.5), (0.99, 2.0), (0.99, 2.5),
       (0.995, 0.5), (0.995, 1.0), (0.995, 1.5), (0.995, 2.0),
       (1.0, 0.5), (1.0, 1.0), (1.0, 1.5), (1.0, 2.0)]


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def stats(I, T):
    """预计算充分统计量，后面所有参数都用代数式算 SSE"""
    If, Tf = I.astype(np.float64), T.astype(np.float64)
    n = If.size
    return {
        "n": n,
        "SI": If.sum(), "ST": Tf.sum(),
        "SII": (If * If).sum(), "SIT": (If * Tf).sum(), "STT": (Tf * Tf).sum(),
    }


def sse_const(s, c):
    # Σ(I-c-T)²
    return s["SII"] - 2 * s["SIT"] + s["STT"] - 2 * c * (s["SI"] - s["ST"]) + c * c * s["n"]


def sse_affine(s, a, b):
    # Σ(aI+b-T)²
    return (a * a * s["SII"] + b * b * s["n"] + s["STT"]
            + 2 * a * b * s["SI"] - 2 * a * s["SIT"] - 2 * b * s["ST"])


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "fixed_affine.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("固定全局参数（不需要任何预测器）在 val_300 上的表现")
    P("=" * 84)

    rec = {("c", c): [] for c in CS}
    rec.update({("aff", a, b): [] for a, b in AFF})
    base_all, c_oracle = [], []

    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        s = stats(I, T)
        n = s["n"]
        p0 = psnr(s["SII"] - 2 * s["SIT"] + s["STT"], n)
        base_all.append(p0)
        c_oracle.append((s["SI"] - s["ST"]) / n)

        for c in CS:
            rec[("c", c)].append(psnr(sse_const(s, c), n) - p0)
        for a, b in AFF:
            rec[("aff", a, b)].append(psnr(sse_affine(s, a, b), n) - p0)

    base_all = np.array(base_all)
    strong = base_all < 24
    P(f"\n样本 {len(base_all)} 张，输入基线 {base_all.mean():.2f} dB，强档 {int(strong.sum())} 张")

    P(f"\n【固定常数减 O = I - c】")
    P(f"{'c':>6s} {'全量':>9s} {'强档':>9s} {'弱档':>9s} {'提升':>6s} {'变差':>6s}")
    P("-" * 52)
    for c in CS:
        g = np.array(rec[("c", c)])
        P(f"{c:6.2f} {g.mean():+9.3f} {g[strong].mean():+9.3f} {g[~strong].mean():+9.3f} "
          f"{int((g > 0.1).sum()):6d} {int((g < -0.1).sum()):6d}")

    P(f"\n【固定仿射 O = a*I + b】")
    P(f"{'a':>6s} {'b':>5s} {'全量':>9s} {'强档':>9s} {'弱档':>9s} {'提升':>6s} {'变差':>6s}")
    P("-" * 60)
    best = (-9e9, None)
    for a, b in AFF:
        g = np.array(rec[("aff", a, b)])
        m = g.mean()
        if m > best[0]:
            best = (m, (a, b))
        P(f"{a:6.3f} {b:5.1f} {m:+9.3f} {g[strong].mean():+9.3f} {g[~strong].mean():+9.3f} "
          f"{int((g > 0.1).sum()):6d} {int((g < -0.1).sum()):6d}")
    P(f"\n固定参数里最好的是 (a,b)={best[1]}，全量 {best[0]:+.3f} dB")

    P(f"\nval 上 oracle 常数 c：均值 {np.mean(c_oracle):.2f}，中位 {np.median(c_oracle):.2f}，"
      f"标准差 {np.std(c_oracle):.2f}，范围 [{min(c_oracle):.1f}, {max(c_oracle):.1f}]")

    # ---------- 训练集上统计 c 的分布，验证固定值安全性 ----------
    P("\n【训练集 400 张抽样：oracle 常数 c 的分布】")
    tfiles = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))[:400]
    tc = []
    for f in tfiles:
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        tc.append(float((I.astype(np.float64) - T.astype(np.float64)).mean()))
    tc = np.array(tc)
    P(f"  c 均值 {tc.mean():.2f}，中位 {np.median(tc):.2f}，标准差 {tc.std():.2f}")
    P(f"  c 的分布分位：5% {np.percentile(tc, 5):.2f} / 25% {np.percentile(tc, 25):.2f} / "
      f"50% {np.percentile(tc, 50):.2f} / 75% {np.percentile(tc, 75):.2f} / 95% {np.percentile(tc, 95):.2f}")
    P(f"  c<0（GT 比输入更亮）的比例：{(tc < 0).mean() * 100:.1f}%")

    log.close()


if __name__ == "__main__":
    main()