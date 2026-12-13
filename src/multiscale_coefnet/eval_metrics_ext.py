# -*- coding: utf-8 -*-
"""
四指标对比：输入 / v3 / v5b / v5c（PSNR、SSIM、NCC、sLMSE）

目的：检验"v5c 最优"这个结论是否依赖指标选择。
结果写入 结果/审计/metrics_ext.txt
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (imread_cn, VIN, VGT, DEV, CoefResNet,
                              multiscale_basis, build_reflection)
from coefnet_v5_train import psnr_ab
from coefnet_v5c_train import CoefNetV5C, multiscale6

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
S = 0.7
CROP = 4
N = 150


def ncc(a, b):
    """归一化互相关（Pearson），对亮度/对比度线性变化不变"""
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-12))


def slmse(a, b, bs=8):
    """1 − 局部块 MSE 均值（灰度，归一化），越大越好"""
    a = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    h, w = a.shape[:2]
    h2, w2 = h // bs * bs, w // bs * bs
    A = a[:h2, :w2].astype(np.float64).reshape(h2 // bs, bs, w2 // bs, bs).transpose(0, 2, 1, 3)
    B = b[:h2, :w2].astype(np.float64).reshape(h2 // bs, bs, w2 // bs, bs).transpose(0, 2, 1, 3)
    return 1.0 - float(((A - B) ** 2).mean()) / (255.0 ** 2)


def ssim_gray(a, b):
    ga = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return float(structural_similarity(ga, gb, data_range=255))


def metrics(I, O, T):
    Ic = I[CROP:-CROP, CROP:-CROP]
    Oc = O[CROP:-CROP, CROP:-CROP]
    Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float32)
    return (psnr_ab(Ic, Tc) if O is I else psnr_ab(Oc, Tc),
            ssim_gray(Oc, Tc), ncc(Oc, Tc), slmse(Oc, Tc))


def main():
    net5 = CoefNetV5C().to(DEV)
    net5.thin.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5c_thin.pth"),
                                         map_location=DEV, weights_only=True))
    net5.eval()
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()

    log = open(os.path.join(OUT, "metrics_ext.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 74)
    P("四指标对比（Benchmarking SIRR, ICCV 2017 口径）")
    P("=" * 74)
    P(f"val {N} 张，裁 {CROP} 边；v5c 锐基强度 s={S}")

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))[:N]
    keys = ("in", "v3", "v5b", "v5c")
    rows = {k: [] for k in keys}
    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            I32 = I.astype(np.float32)
            gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
            X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)

            # v3：4 基传统解
            basis = torch.from_numpy(multiscale_basis(gray)[None]).float().to(DEV)
            R3 = build_reflection(net3(X), basis, (h, w))[0, 0].cpu().numpy()
            O3 = np.clip(I32 - R3[:, :, None], 0, 255)

            # v5b / v5c
            b6 = torch.from_numpy(multiscale6(gray)[None]).float().to(DEV)
            R5b = net5.base(X, b6[:, 2:].contiguous())
            dthin = net5.thin(X)
            du = F.interpolate(dthin, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, 2, h, w)
            Rthin = (du * b6[:, None, :2]).sum(2)
            R5c = R5b + S * Rthin
            O5b = np.clip(I32 - R5b[0].permute(1, 2, 0).cpu().numpy(), 0, 255)
            O5c = np.clip(I32 - R5c[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

            for key, O in (("in", I32), ("v3", O3), ("v5b", O5b), ("v5c", O5c)):
                rows[key].append(metrics(I32, O, T))
            if (k + 1) % 50 == 0:
                P(f"  {k + 1}/{len(vf)} …")

    names = ("PSNR", "SSIM", "NCC", "sLMSE")
    P(f"\n{'指标':<8}" + "".join(f"{k:>12}" for k in keys))
    for i, nm in enumerate(names):
        P(f"{nm:<8}" + "".join(f"{np.mean([r[i] for r in rows[k]]):>12.4f}" for k in keys))
    P(f"\n样本 {len(rows['in'])} 张；sLMSE/NCC 越大越好")
    P("\n各指标下 v5c 是否最优：")
    for i, nm in enumerate(names):
        vals = {k: np.mean([r[i] for r in rows[k]]) for k in keys}
        best = max(vals, key=vals.get)
        P(f"  {nm:<6} 最优 = {best}")
    log.close()


if __name__ == "__main__":
    main()
