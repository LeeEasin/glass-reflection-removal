# -*- coding: utf-8 -*-
"""
方案 P4：只补"局部异常变暗"的凹坑（不需要 GT，纯传统后处理）

为什么全局仿射不行（probe_bias_correct 已证）：
  反射区掩码里大部分像素 v3 已处理正确，一刀切拉亮会把对的改错，
  连 oracle 仿射都从 +2.447 掉到 +1.056。

正确思路：区分"整体变暗"（去反射的正常结果）和"局部凹坑"（减过头）。
  整体变暗 = 反射是加性亮层，去掉后理应变暗 → 不该补
  局部凹坑 = 空间上不均匀的额外变暗 → 该补

如何在无 GT 的情况下区分？
  在对数域计算亮度变化 d = log(O) - log(I)（负值=变暗）
  用大尺度高斯模糊得到"平滑趋势" d_s
  残差 pit = d - d_s，负值部分即"局部额外变暗的凹坑"
  补偿：O' = O * exp(-min(pit,0) * λ)

λ 在训练集上与 GT 对比确定，不在 val 上调。

结论写入 结果/审计/pit_fill.txt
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
SIGMA_SMOOTH = 25      # 大尺度趋势的平滑半径
SIGMA_PIT = 3          # 凹坑检测的平滑（抑制噪声）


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


def pit_fill(I, O, lam, mode="log"):
    """
    补局部凹坑。mode:
      log  —— 对数域残差（推荐，符合亮度乘性直觉）
      lin  —— 线性域残差
    """
    Ig = cv2.cvtColor(I.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
    Og = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0

    if mode == "log":
        d = np.log(Og) - np.log(Ig)
    else:
        d = (Og - Ig) / 255.0

    d_s = cv2.GaussianBlur(d, (0, 0), SIGMA_SMOOTH)
    pit = d - d_s
    pit = cv2.GaussianBlur(pit, (0, 0), SIGMA_PIT)
    neg = np.minimum(pit, 0.0)             # 只取"额外变暗"的部分
    comp = -neg * lam                      # 补偿量（正值）

    if mode == "log":
        gain = np.exp(comp)[:, :, None]
        return np.clip(O.astype(np.float32) * gain, 0, 255)
    else:
        add = comp * 255.0
        return np.clip(O.astype(np.float32) + add[:, :, None], 0, 255)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "pit_fill.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("方案 P4：只补局部异常变暗的凹坑（无 GT，纯后处理）")
    P(f"趋势平滑 sigma={SIGMA_SMOOTH}，凹坑平滑 sigma={SIGMA_PIT}")
    P("=" * 82)

    LAMS = [0.2, 0.4, 0.6, 0.8, 1.0]

    # ---------- 训练集选 λ ----------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(303)
    pick = rng.choice(len(tf), size=80, replace=False)
    tr_gain = {l: [] for l in LAMS}
    for i in pick:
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
        O, _ = infer(net, I)
        p0 = psnr(O, T)
        for l in LAMS:
            O2 = pit_fill(I, O, l)
            tr_gain[l].append(psnr(O2.astype(np.uint8), T) - p0)

    P("\n训练集 80 张裁剪上的增益（用于选 λ）：")
    best_l, best_g = None, -9e9
    for l in LAMS:
        g = np.mean(tr_gain[l])
        P(f"  λ={l:.1f}: {g:+.4f} dB")
        if g > best_g:
            best_g, best_l = g, l
    P(f"  → 训练集选出 λ={best_l}（增益 {best_g:+.4f}）")

    # ---------- val 验证 ----------
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l = []
    res = {l: [] for l in LAMS}
    res_lin = {l: [] for l in LAMS}

    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            O, _ = infer(net, I)
            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(Ic, Tc))
            for l in LAMS:
                O2 = pit_fill(I, O, l)
                res[l].append(psnr(O2[CROP:-CROP, CROP:-CROP], Tc))
                O3 = pit_fill(I, O, l, mode="lin")
                res_lin[l].append(psnr(O3[CROP:-CROP, CROP:-CROP], Tc))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    strong = base < 24

    P(f"\n{'=' * 74}")
    P("val_300 结果")
    P("=" * 74)
    P(f"{'方案':30s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'变差':>6s}")
    P("-" * 74)
    P(f"{'输入基线':30s} {base.mean():9.3f} {'—':>9s} {'—':>9s} {'—':>6s}")
    P(f"{'v3 原样（对照，已知值）':30s} {31.511:9.3f} {'+2.447':>9s} {'+5.194':>9s} {37:>6d}")
    for l in LAMS:
        a = np.array(res[l])
        d = a - base
        P(f"{'P4 对数域 λ=' + str(l):30s} {a.mean():9.3f} {d.mean():+9.3f} "
          f"{d[strong].mean():+9.3f} {int((d < -0.1).sum()):6d}")
    for l in LAMS:
        a = np.array(res_lin[l])
        d = a - base
        P(f"{'P4 线性域 λ=' + str(l):30s} {a.mean():9.3f} {d.mean():+9.3f} "
          f"{d[strong].mean():+9.3f} {int((d < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()