# -*- coding: utf-8 -*-
"""
SSIM 评测：输入 / v3 / v5b 三者的结构相似度（分层抽 150 张）

PSNR 对"结构错乱"不敏感，SSIM 的对比度/结构项能反映"反射形状是否还在"。
输出 结果/审计/ssim_eval.txt
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, imread_cn, multiscale_basis, VIN, VGT
from coefnet_v5_train import CorrNet, psnr_ab

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CROP = 4
N = 150


def ssim_of(a, b):
    """a,b: uint8 BGR，返回彩色 SSIM"""
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def main():
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()
    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                    map_location=DEV, weights_only=True))
    corr.eval()

    log = open(os.path.join(OUT, "ssim_eval.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 64)
    P("SSIM 评测（分层抽 150 张）")
    P("=" * 64)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    # 按输入 PSNR 分层抽样
    tmp = []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
        tmp.append((psnr_ab(Ic, Tc), f))
    tmp.sort()
    pick = [f for _, f in tmp[::max(1, len(tmp) // N)][:N]]

    rows = []
    for k, f in enumerate(pick):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        h, w = I.shape[:2]
        I32 = I.astype(np.float32)
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            a = net3(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            R3 = (au * Bs).sum(1, keepdim=True).repeat(1, 3, 1, 1)
            d = corr(X)
            du = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, 4, h, w)
            R5 = ((au[:, None] + du) * Bs[:, None]).sum(2)
        O3 = np.clip(I32 - R3[0].permute(1, 2, 0).cpu().numpy(), 0, 255).astype(np.uint8)
        O5 = np.clip(I32 - R5[0].permute(1, 2, 0).cpu().numpy(), 0, 255).astype(np.uint8)

        sl = (slice(CROP, -CROP), slice(CROP, -CROP))
        It, Tt = I[sl], T[sl]
        O3t, O5t = O3[sl], O5[sl]
        rows.append((ssim_of(It, Tt), ssim_of(O3t, Tt), ssim_of(O5t, Tt),
                     psnr_ab(I32[sl], T.astype(np.float32)[sl])))
        if (k + 1) % 30 == 0:
            P(f"  {k + 1}/{len(pick)} …")

    arr = np.array(rows)
    base_ssim, v3_ssim, v5_ssim, base_p = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    hard = base_p < 24
    P(f"\n全部 {len(rows)} 张：")
    P(f"  输入 SSIM : {base_ssim.mean():.4f}")
    P(f"  v3   SSIM : {v3_ssim.mean():.4f}  ({v3_ssim.mean() - base_ssim.mean():+.4f})")
    P(f"  v5b  SSIM : {v5_ssim.mean():.4f}  ({v5_ssim.mean() - base_ssim.mean():+.4f})")
    P(f"\n强反射子集（输入 PSNR<24，{int(hard.sum())} 张）：")
    P(f"  输入 SSIM : {base_ssim[hard].mean():.4f}")
    P(f"  v3   SSIM : {v3_ssim[hard].mean():.4f}  ({v3_ssim[hard].mean() - base_ssim[hard].mean():+.4f})")
    P(f"  v5b  SSIM : {v5_ssim[hard].mean():.4f}  ({v5_ssim[hard].mean() - base_ssim[hard].mean():+.4f})")
    log.close()


if __name__ == "__main__":
    main()
