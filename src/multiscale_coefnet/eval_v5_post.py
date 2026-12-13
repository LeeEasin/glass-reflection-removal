# -*- coding: utf-8 -*-
"""
v5 输出上的后处理测试：门控对比度恢复还要不要？

背景：v6 管线的"块级增益 + 门控λ"是针对 v3 输出拟合/调的，
v5 已经把减法补强（32.239），后处理的参数未必还合适。
本脚本只测最省事的一步：v5 原样 / 门控λ 两档，看是否还有额外收益。
（块级增益系数是对 v3 输出拟合的，已过时，需重拟合后再测。）

输出 结果/审计/eval_v5_post.txt
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, imread_cn, multiscale_basis
from coefnet_v5_train import CorrNet
from probe_contrast_restore import contrast_restore

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CROP = 4
SIGMAS = (8, 16, 32, 64)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()
    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5_corr.pth"),
                                    map_location=DEV, weights_only=True))
    corr.eval()

    log = open(os.path.join(OUT, "eval_v5_post.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 70)
    P("v5 输出上的后处理测试（门控对比度恢复）")
    P("=" * 70)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    res = {k: [] for k in ["base", "v5", "gate03", "gate05", "gate07"]}
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        h, w = I.shape[:2]
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            a = net3(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            d = corr(X)
            du = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, len(SIGMAS), h, w)
            R5 = ((au[:, None] + du) * Bs[:, None]).sum(2)
        R5n = R5[0].mean(0).cpu().numpy()          # 灰度化供门控使用
        O5 = np.clip(I32 - R5[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

        Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)
        res["base"].append(psnr(I32[CROP:-CROP, CROP:-CROP], Tc))
        res["v5"].append(psnr(O5[CROP:-CROP, CROP:-CROP], Tc))
        if float(np.percentile(R5n, 95)) > 25:
            for lam in (0.3, 0.5, 0.7):
                Og = contrast_restore(O5, R5n, lam, 21)
                res[f"gate{str(lam).replace('.', '')}"].append(
                    psnr(Og[CROP:-CROP, CROP:-CROP], Tc))
        else:
            for lam in (0.3, 0.5, 0.7):
                res[f"gate{str(lam).replace('.', '')}"].append(res["v5"][-1])
        if (k + 1) % 60 == 0:
            P(f"  {k + 1}/{len(vf)} …")

    base = np.array(res["base"])
    names = [("v5", "v5 原样"), ("gate03", "v5+门控λ=0.3"),
             ("gate05", "v5+门控λ=0.5"), ("gate07", "v5+门控λ=0.7")]
    P(f"\n输入基线: {base.mean():.3f}")
    for key, nm in names:
        a = np.array(res[key])
        P(f"  {nm:14s}: {a.mean():.3f}  ({a.mean() - base.mean():+.3f})")
    log.close()


if __name__ == "__main__":
    main()
