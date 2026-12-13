# -*- coding: utf-8 -*-
"""
拟合"块级增益回归"的系数并保存（供 demo / 最终管线使用）

原理（探针 92 / 92b）：把整图切 8×8 块（块约 500 像素，增益信号只在这个粗尺度存在），
每块算 8 个统计特征（主要是 R̂ 均值、R̂ 平方等），用训练集上"块级最小二乘最优增益 g*"
做线性回归拟合。推理时只用特征预测每块增益 g，再按 O' = μ + (O−μ)·g 恢复对比度。

注意：R̂ 必须用"推理时同一份"的有符号浮点值。旧版从缓存 train_R 读（uint8 ×5 存储，
负 R 被截断成 0），训练特征与推理分布不一致；本版改为对训练图直接跑 v3 网络重算 R̂。

系数保存到 weights/block_gain.npz：
  Xm / Xs   —— 特征标准化的均值和标准差
  coef      —— 回归系数（前 8 个对应标准化特征，最后一个是截距）
结果写入 结果/审计/fit_block_gain.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_contrast_restore import local_stats
from coefnet_v3_train import (CoefResNet, DEV, multiscale_basis,
                              build_reflection)

CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
W_V3 = os.path.join(WDIR, "coefnet_v3.pth")

G = 8          # 全图切 8×8 块
K = 21         # 局部统计窗口
G_LO, G_HI = 1.0, 2.5   # G_LO=1：只允许增对比度、不允许压暗（oracle 上界受此约束）
NTRAIN = 300   # 用多少张训练图拟合（与探针 92b 一致，随机种子 0）


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def gray_of(O):
    """O（uint8 或 float）→ 灰度 float32，特征统计一律在灰度上做"""
    return cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)


def block_feats(O, Rf, g=G, k=K):
    """算每块的 8 个特征（不需要真值，推理时也能算）。
    返回 F（8×g×g）和整图局部均值 mu（重建时要用）"""
    og = gray_of(O)
    mu, sd = local_stats(og, k)
    h, w = og.shape
    ys = np.linspace(0, h, g + 1).astype(int)
    xs = np.linspace(0, w, g + 1).astype(int)
    # 透射率估计 t̂（与对比度恢复同一套）
    q70 = float(np.percentile(sd, 70))
    t = np.clip(sd / max(q70, 1.0), 0.45, 1.0)
    D = O.astype(np.float32) - mu[:, :, None]
    F = np.zeros((8, g, g), np.float32)
    for i in range(g):
        for j in range(g):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            Dp = D[sl]
            npx = Dp.shape[0] * Dp.shape[1]
            rm = float(Rf[sl].mean())
            F[0, i, j] = rm
            F[1, i, j] = float(np.percentile(Rf[sl], 95))
            F[2, i, j] = rm * rm
            F[3, i, j] = float(t[sl].mean())
            F[4, i, j] = float(np.percentile(t[sl], 10))
            F[5, i, j] = float(sd[sl].mean())
            F[6, i, j] = float(og[sl].mean())
            F[7, i, j] = float(np.log((Dp * Dp).sum() / npx + 1.0))
    return F, mu


def block_oracle(O, T, g=G, k=K):
    """块级最小二乘最优增益（拟合标签用，需要真值）"""
    og = gray_of(O)
    mu, _ = local_stats(og, k)
    h, w = og.shape
    ys = np.linspace(0, h, g + 1).astype(int)
    xs = np.linspace(0, w, g + 1).astype(int)
    D = O.astype(np.float32) - mu[:, :, None]
    Gm = T.astype(np.float32) - mu[:, :, None]
    gmap = np.ones((g, g), np.float32)
    for i in range(g):
        for j in range(g):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            Dp = D[sl]
            Gp = Gm[sl]
            gmap[i, j] = np.clip(float((Dp * Gp).sum()) / max(float((Dp * Dp).sum()), 1e-6),
                                 G_LO, G_HI)
    return gmap, mu


def predict_gain(O, Rf, W):
    """推理入口：算特征 → 标准化 → 线性回归 → 增益图（8×8）"""
    F, mu = block_feats(O, Rf, int(W["G"]), int(W["K"]))
    xn = (F.reshape(8, -1).T - W["Xm"]) / W["Xs"]
    coef = W["coef"]
    gp = np.clip(xn @ coef[:-1] + coef[-1], G_LO, G_HI).reshape(int(W["G"]), int(W["G"]))
    return gp, mu


def apply_block_gain(O, gmap, mu):
    """按块级增益图重建：O' = μ + (O−μ)·g（g 双线性放大到全图）"""
    h, w = O.shape[:2]
    gfull = cv2.resize(gmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    D = O.astype(np.float32) - mu[:, :, None]
    out = mu[:, :, None] + D * gfull[:, :, None]
    return np.clip(out, 0, 255)


def infer_R(net, I):
    """用 v3 网络重算有符号反射层（与 pipeline_final 推理完全同一套）"""
    If = I.astype(np.float32)
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
    return R


def main():
    log = open(os.path.join(OUT, "fit_block_gain.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 74)
    P("拟合块级增益回归系数（训练集 300 张，与探针 92b 同设置）")
    P("特征用网络现场重算的有符号 R̂（不再读截断缓存）")
    P("=" * 74)

    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W_V3, map_location=DEV, weights_only=True))
    net.eval()

    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(0)
    sel = rng.choice(len(tf), NTRAIN, replace=False)

    FX, FY = [], []
    for k, idx in enumerate(sel):
        f = tf[idx]
        I = imread_cn(os.path.join(tin, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        R = infer_R(net, I)                       # 有符号浮点 R̂
        O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
        gmap, F = block_oracle(O, T)
        F2, mu2 = block_feats(O, R)               # 特征必须用推理时同一套函数算
        FX.append(F2.reshape(8, -1).T)
        FY.append(gmap.flatten())
        if (k + 1) % 100 == 0:
            P(f"  train {k + 1}/{NTRAIN} …")

    X = np.concatenate(FX)
    Y = np.concatenate(FY)
    # 标准化 + 截距，最小二乘
    Xm = X.mean(0)
    Xs_ = X.std(0) + 1e-9
    Xn = (X - Xm) / Xs_
    A = np.hstack([Xn, np.ones((len(Xn), 1))])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    pred = A @ coef

    fnames = ["R̂均值", "R̂p95", "R̂均值²", "t̂均值", "t̂p10", "σ均值", "亮度", "log D能量"]
    P(f"块级 g* 统计（n={len(Y)}）：均值 {Y.mean():.3f} std {Y.std():.3f}")
    for i, fn in enumerate(fnames):
        P(f"  相关 g*×{fn:9s}: {np.corrcoef(X[:, i], Y)[0, 1]:+.3f}")
    P(f"回归：拟合相关 {np.corrcoef(pred, Y)[0, 1]:.3f}  RMSE "
      f"{float(np.sqrt(((pred - Y) ** 2).mean())):.3f}")
    P(f"系数（标准化）: {np.round(coef[:-1], 3)}  截距 {coef[-1]:.3f}")

    np.savez(os.path.join(WDIR, "block_gain.npz"),
             Xm=Xm, Xs=Xs_, coef=coef.astype(np.float64),
             G=G, K=K)
    P(f"\n已保存 → {os.path.join(WDIR, 'block_gain.npz')}")
    log.close()


if __name__ == "__main__":
    main()
