# -*- coding: utf-8 -*-
"""
探针 90：整图级增益的可预测性（GainNet 的最终裁决）

尺度测试结论（探针 89b/诊断）：增益信号只在粗尺度存在
  整图 +0.99 / 256px +0.38 / 128px ≈0 / 64px −0.34
网络 64px 网格学不到东西（已停训）。最后一个问题：
**整图级最优增益 g* 能否从图像特征预测？**

  1. train 抽 300 张：g* = 全图 LS 解（clip [1,2.5]），提取 6 个特征
  2. 线性回归 g* ~ 特征
  3. val_300：用预测增益 vs 固定λ=0.5 vs 门控 vs g* oracle

若预测增益 > 门控定稿(31.564) → 有真实空间（甚至可以直接用回归公式，纯传统！）；
否则 → 增益方向整体证伪，定稿 31.564。
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_contrast_restore import local_stats

CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
K = 21
G_LO, G_HI = 1.0, 2.5


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def gstar_and_features(O, T, R):
    """返回 (g* oracle, 特征向量)"""
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, sd = local_stats(og, K)
    D = O.astype(np.float32) - mu[:, :, None]
    G = T.astype(np.float32) - mu[:, :, None]
    gs = float((D * G).sum() / max((D * D).sum(), 1e-6))
    gs = float(np.clip(gs, G_LO, G_HI))
    # 特征（不依赖真值）
    Rf = R.astype(np.float32)
    q70 = float(np.percentile(sd, 70))
    t = np.clip(sd / max(q70, 1.0), 0.45, 1.0)
    feats = [Rf.mean(), np.percentile(Rf, 95), t.mean(), np.percentile(t, 10),
             float(og.mean()), float(sd.mean())]
    return gs, feats


def apply_gain(O, g):
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, _ = local_stats(og, K)
    out = mu[:, :, None] + (O.astype(np.float32) - mu[:, :, None]) * g
    return np.clip(out, 0, 255)


def main():
    log = open(os.path.join(OUT, "gain_predict.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    # ---- 1. 训练集抽 300 张：g* + 特征 ----
    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(0)
    sel = rng.choice(len(tf), 300, replace=False)
    Xs, Ys = [], []
    for k, idx in enumerate(sel):
        f = tf[idx]
        O = imread_cn(os.path.join(CACHE, "train_out", f))
        T = imread_cn(os.path.join(TGT, f))
        R = cv2.imdecode(np.fromfile(os.path.join(CACHE, "train_R", f), dtype=np.uint8), -1)
        if O is None or T is None or R is None or O.shape != T.shape:
            continue
        gs, feats = gstar_and_features(O, T, R)
        Xs.append(feats)
        Ys.append(gs)
        if (k + 1) % 60 == 0:
            P(f"  train {k + 1}/300 …")
    X = np.array(Xs)
    Y = np.array(Ys)
    P(f"训练集 g* 统计（n={len(Y)}）：均值 {Y.mean():.3f} 分位 25/50/75/90 "
      f"{np.percentile(Y,25):.2f}/{np.percentile(Y,50):.2f}/{np.percentile(Y,75):.2f}/{np.percentile(Y,90):.2f}")
    fnames = ["R均值", "R_p95", "t均值", "t_p10", "亮度", "σ均值"]
    for i, fn in enumerate(fnames):
        c = np.corrcoef(X[:, i], Y)[0, 1]
        P(f"  特征相关 g*×{fn:8s}: {c:+.3f}")

    # ---- 2. 线性回归（含截距，标准化） ----
    Xm = X.mean(0)
    Xs_ = X.std(0) + 1e-9
    Xn = (X - Xm) / Xs_
    A = np.hstack([Xn, np.ones((len(Xn), 1))])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    P(f"\n线性回归系数（标准化特征）：{np.round(coef[:-1], 3)} 截距 {coef[-1]:.3f}")
    pred_tr = np.hstack([Xn, np.ones((len(Xn), 1))]) @ coef
    P(f"训练拟合相关：{np.corrcoef(pred_tr, Y)[0, 1]:.3f}  "
      f"RMSE {float(np.sqrt(((pred_tr - Y) ** 2).mean())):.3f}")

    # ---- 3. val_300 验证 ----
    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l, pred_l, oracle_l, fixed_l = [], [], [], [], []
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(CACHE, "val_input", f))
        O = imread_cn(os.path.join(CACHE, "val_out", f))
        T = imread_cn(os.path.join(VGT, f))
        R = cv2.imdecode(np.fromfile(os.path.join(CACHE, "val_R", f), dtype=np.uint8), -1)
        if I is None or O is None or T is None or R is None or I.shape != T.shape:
            continue
        gs, feats = gstar_and_features(O, T, R)
        xn = (np.array(feats) - Xm) / Xs_
        gp = float(np.clip(np.dot(xn, coef[:-1]) + coef[-1], G_LO, G_HI))

        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
        base_l.append(psnr(Ic, Tc))
        v3_l.append(psnr(O[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        pred_l.append(psnr(apply_gain(O, gp)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        oracle_l.append(psnr(apply_gain(O, gs)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        fixed_l.append(psnr(apply_gain(O, 1.05)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        if (k + 1) % 100 == 0:
            P(f"  val {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    strong = base < 24
    P(f"\n{'=' * 66}")
    P(f"val_300 结果（n={len(base)}）")
    P("=" * 66)
    for nm, a in [("输入基线", base), ("v3 原样", v3_l), ("v3+恒定g=1.05", fixed_l),
                  ("v3+回归预测增益", pred_l), ("v3+g* oracle（上界）", oracle_l)]:
        a = np.array(a)
        if nm == "输入基线":
            P(f"  {nm:18s}: {a.mean():9.3f}")
        else:
            d = a - base
            P(f"  {nm:18s}: {a.mean():9.3f} ({d.mean():+.3f})  强档 {d[strong].mean():+.3f}  "
              f"变差 {int((d < -0.1).sum())}")
    log.close()


if __name__ == "__main__":
    main()
