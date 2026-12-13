# -*- coding: utf-8 -*-
"""
验证方案 P1：在反射区内做仿射色彩校正能拿多少？

反射区掩码只用输入可得的量（R̂ 的幅度），不用 GT。

测四种：
  C0 不做任何校正（v3 原样）
  C1 oracle 仿射（逐图逐通道用 GT 求最优 a,b）—— 上界
  C2 oracle 仿射但 a,b 全图共享（不逐通道）
  C3 固定参数（训练集统计的 a,b，逐通道）—— 实际可用

结论写入 结果/审计/bias_correct.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CROP = 4
R_THR = 2.0          # 反射区阈值：R̂ > 2 灰阶


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def infer(net, I):
    If = I.astype(np.float32)
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
    O = np.clip(If - R[:, :, None], 0, 255)
    return O, R


def fit_affine(x, y):
    """最小二乘 O = a*T + b，返回 (a,b)"""
    xm, ym = x.mean(), y.mean()
    xv = ((x - xm) ** 2).mean()
    if xv < 1e-6:
        return 1.0, 0.0
    a = float(((x - xm) * (y - ym)).mean() / xv)
    return a, float(ym - a * xm)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "bias_correct.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("方案 P1：反射区仿射色彩校正的上界与可行性")
    P(f"反射区定义：R̂ > {R_THR} 灰阶（只用输入可得信息，不用 GT）")
    P("=" * 82)

    # ---------- 先在训练集上统计固定 (a,b) ----------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(202)
    tr_pick = rng.choice(len(tf), size=150, replace=False)
    tr_ab = []
    for i in tr_pick:
        f = tf[i]
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        h, w = I.shape[:2]
        s = 512
        if h < s or w < s:
            continue
        y0, x0 = np.random.randint(0, h - s + 1), np.random.randint(0, w - s + 1)
        I = I[y0:y0 + s, x0:x0 + s]
        T = T[y0:y0 + s, x0:x0 + s]
        O, R = infer(net, I)
        m = R > R_THR
        if m.sum() < 5000:
            continue
        ab = []
        for c in range(3):
            a, b = fit_affine(T[:, :, c][m].astype(np.float32), O[:, :, c][m].astype(np.float32))
            ab.append((a, b))
        tr_ab.append(ab)
    tr_ab = np.array(tr_ab)     # (N,3,2)
    fix_a = np.median(tr_ab[:, :, 0], axis=0)
    fix_b = np.median(tr_ab[:, :, 1], axis=0)
    P(f"\n训练集统计的固定校正参数（{len(tr_ab)} 张的中位数）：")
    for c, nm in enumerate(["B", "G", "R"]):
        P(f"  {nm}: a={fix_a[c]:.3f}  b={fix_b[c]:+.2f}")

    # ---------- 验证 ----------
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, c0, c1, c2, c3 = [], [], [], [], []

    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            O, R = infer(net, I)
            m = R > R_THR
            if m.sum() < 2000:
                m = R > np.percentile(R, 90)

            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Oc = O[CROP:-CROP, CROP:-CROP]
            mc = m[CROP:-CROP, CROP:-CROP]
            n = Ic.size
            base_l.append(psnr(Ic, Tc))
            c0.append(psnr(Oc, Tc))

            # C1 oracle 逐通道仿射
            O1 = O.copy()
            for c in range(3):
                a, b = fit_affine(T[:, :, c][m].astype(np.float32), O[:, :, c][m].astype(np.float32))
                O1[:, :, c][m] = np.clip(a * O[:, :, c][m] + b, 0, 255)
            c1.append(psnr(O1[CROP:-CROP, CROP:-CROP], Tc))

            # C2 oracle 单组仿射（三通道共用）
            og = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            tg = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            a, b = fit_affine(tg[m], og[m])
            O2 = O.copy()
            for c in range(3):
                O2[:, :, c][m] = np.clip(a * O[:, :, c][m] + b, 0, 255)
            c2.append(psnr(O2[CROP:-CROP, CROP:-CROP], Tc))

            # C3 固定参数
            O3 = O.copy()
            for c in range(3):
                O3[:, :, c][m] = np.clip(fix_a[c] * O[:, :, c][m] + fix_b[c], 0, 255)
            c3.append(psnr(O3[CROP:-CROP, CROP:-CROP], Tc))

            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    c0, c1, c2, c3 = map(np.array, (c0, c1, c2, c3))
    strong = base < 24

    P(f"\n{'=' * 74}")
    P("val_300 结果")
    P("=" * 74)
    P(f"{'方案':34s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'变差':>6s}")
    P("-" * 74)
    P(f"{'输入基线':34s} {base.mean():9.3f} {'—':>9s} {'—':>9s} {'—':>6s}")
    for nm, arr in [("C0 v3 原样（不校正）", c0),
                    ("C1 oracle 逐通道仿射", c1),
                    ("C2 oracle 单组仿射", c2),
                    ("C3 固定参数（实际可用）", c3)]:
        d = arr - base
        P(f"{nm:34s} {arr.mean():9.3f} {d.mean():+9.3f} {d[strong].mean():+9.3f} "
          f"{int((d < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()