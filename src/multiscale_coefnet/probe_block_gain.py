# -*- coding: utf-8 -*-
"""
探针 92：粗块级（全图 8×8）增益的特征可预测性 —— 增益方向的最后一块石头

已知：
  整图级 g* ≈ 常数（回归只 +0.008）；64px 块 oracle 是噪声（−0.34）；
  但全图 8×8（≈500px 块）oracle 在 val +0.57（相对 v3）。
本探针：块级 g* 能否用块局部特征线性预测？
  train 300 张：每块 g*（LS，clip[1,2.5]）+ 4 个块特征（R̂均值/t̂均值/σ均值/亮度）
  线性回归 → val 应用（块增益双线性放大）
  对照：v3 / 常数+门控λ（当前最优 31.634）/ 块级 oracle
若预测 > 31.634 → 有空间（且是传统公式！）；否则增益方向终结。
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_contrast_restore import local_stats, contrast_restore

CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
K = 21
G = 8           # 全图 8×8 块
G_LO, G_HI = 1.0, 2.5
G_CH = [1.0233, 1.0249, 1.0131]   # 探针 91 训练拟合的逐通道常数


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def block_gain_oracle_and_feats(O, T, Rf):
    """返回 (gmap oracle 8×8, 特征图 4×8×8, mu)"""
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, sd = local_stats(og, K)
    h, w = og.shape
    gh, gw = G, G
    # 块边界（处理任意分辨率）
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    D = O.astype(np.float32) - mu[:, :, None]
    Gm = T.astype(np.float32) - mu[:, :, None]
    q70 = float(np.percentile(sd, 70))
    t = np.clip(sd / max(q70, 1.0), 0.45, 1.0)
    gmap = np.ones((gh, gw), np.float32)
    feats = np.zeros((4, gh, gw), np.float32)
    for i in range(gh):
        for j in range(gw):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            Dp = D[sl]
            Gp = Gm[sl]
            num = float((Dp * Gp).sum())
            den = float((Dp * Dp).sum())
            gmap[i, j] = np.clip(num / max(den, 1e-6), G_LO, G_HI)
            feats[0, i, j] = Rf[sl].mean()
            feats[1, i, j] = t[sl].mean()
            feats[2, i, j] = sd[sl].mean()
            feats[3, i, j] = og[sl].mean()
    return gmap, feats, mu


def apply_const(O, gch=G_CH):
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, _ = local_stats(og, K)
    D = O.astype(np.float32) - mu[:, :, None]
    out = mu[:, :, None] + D * np.array(gch, np.float32)[None, None, :]
    return np.clip(out, 0, 255)


def apply_block_gain(O, gmap, mu=None):
    h, w = O.shape[:2]
    if mu is None:
        og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        mu, _ = local_stats(og, K)
    gfull = cv2.resize(gmap, (w, h), interpolation=cv2.INTER_LINEAR)
    D = O.astype(np.float32) - mu[:, :, None]
    out = mu[:, :, None] + D * gfull[:, :, None]
    return np.clip(out, 0, 255)


def main():
    log = open(os.path.join(OUT, "block_gain.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 74)
    P("探针 92：粗块级（全图 8×8）增益的特征可预测性")
    P("=" * 74)

    # ---- 1. train 拟合 ----
    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(0)
    sel = rng.choice(len(tf), 300, replace=False)
    FX, FY = [], []
    for k, idx in enumerate(sel):
        f = tf[idx]
        O = imread_cn(os.path.join(CACHE, "train_out", f))
        T = imread_cn(os.path.join(TGT, f))
        R = cv2.imdecode(np.fromfile(os.path.join(CACHE, "train_R", f), dtype=np.uint8), -1)
        if O is None or T is None or R is None or O.shape != T.shape:
            continue
        gmap, feats, _ = block_gain_oracle_and_feats(O, T, R.astype(np.float32) / 5.0)
        FX.append(feats.reshape(4, -1).T)
        FY.append(gmap.flatten())
        if (k + 1) % 100 == 0:
            P(f"  train {k + 1}/300 …")
    X = np.concatenate(FX)
    Y = np.concatenate(FY)
    P(f"块级 g* 统计（n={len(Y)} 块）：均值 {Y.mean():.3f} std {Y.std():.3f} "
      f"p50/p75/p90 {np.percentile(Y,50):.2f}/{np.percentile(Y,75):.2f}/{np.percentile(Y,90):.2f}")
    fnames = ["R̂块均值", "t̂块均值", "σ块均值", "亮度块均值"]
    for i, fn in enumerate(fnames):
        P(f"  相关 g*×{fn:10s}: {np.corrcoef(X[:, i], Y)[0, 1]:+.3f}")

    # ---- 2. 线性回归 ----
    Xm = X.mean(0)
    Xs_ = X.std(0) + 1e-9
    Xn = (X - Xm) / Xs_
    A = np.hstack([Xn, np.ones((len(Xn), 1))])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    pred = A @ coef
    P(f"回归：拟合相关 {np.corrcoef(pred, Y)[0, 1]:.3f}  "
      f"RMSE {float(np.sqrt(((pred - Y) ** 2).mean())):.3f}（Y std {Y.std():.3f}）")
    P(f"系数（标准化）: {np.round(coef[:-1], 3)}  截距 {coef[-1]:.3f}")

    # ---- 3. val 验证 ----
    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))
    rows = {k: [] for k in ["base", "v3", "best", "breg", "borc"]}
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(CACHE, "val_input", f))
        O = imread_cn(os.path.join(CACHE, "val_out", f))
        T = imread_cn(os.path.join(VGT, f))
        R = cv2.imdecode(np.fromfile(os.path.join(CACHE, "val_R", f), dtype=np.uint8), -1)
        if I is None or O is None or T is None or R is None or I.shape != T.shape:
            continue
        Of = O.astype(np.float32)
        Rf = R.astype(np.float32) / 5.0

        gmap, feats, mu = block_gain_oracle_and_feats(Of, T, Rf)
        xn = (feats.reshape(4, -1).T - Xm) / Xs_
        gp = np.clip(xn @ coef[:-1] + coef[-1], G_LO, G_HI).reshape(G, G)

        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
        rows["base"].append(psnr(Ic, Tc))
        rows["v3"].append(psnr(Of[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        # 当前最优：逐通道常数 + 门控λ
        Og = apply_const(Of)
        if float(np.percentile(Rf, 95)) > 25.0:
            Og = contrast_restore(Og, Rf, 0.5, 21)
        rows["best"].append(psnr(Og[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        # 块级回归预测
        rows["breg"].append(psnr(apply_block_gain(Of, gp, mu)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        # 块级 oracle
        rows["borc"].append(psnr(apply_block_gain(Of, gmap, mu)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        if (k + 1) % 100 == 0:
            P(f"  val {k + 1}/{len(vf)} …")

    base = np.array(rows["base"])
    strong = base < 24
    P(f"\n{'=' * 66}")
    P(f"val_300 结果（n={len(base)}）")
    P("=" * 66)
    for nm, key in [("输入基线", "base"), ("v3 原样", "v3"),
                    ("当前最优(常数+门控λ)", "best"),
                    ("块级回归预测增益", "breg"),
                    ("块级 oracle（上界）", "borc")]:
        a = np.array(rows[key])
        if key == "base":
            P(f"  {nm:22s}: {a.mean():9.3f}")
        else:
            d = a - base
            P(f"  {nm:22s}: {a.mean():9.3f} ({d.mean():+.3f})  强档 {d[strong].mean():+.3f}  "
              f"变差 {int((d < -0.1).sum())}")
    log.close()


if __name__ == "__main__":
    main()
