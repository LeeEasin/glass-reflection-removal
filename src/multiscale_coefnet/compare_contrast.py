# -*- coding: utf-8 -*-
"""对比图：输入 / v3 / v3+对比度恢复 / 真值（含用户圈出的两张）"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)
from probe_contrast_restore import contrast_restore

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CROP = 4
CASES = ["val_0029.jpg", "val_0035.jpg", "val_0015.jpg", "val_0055.jpg"]


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt, color=(255, 255, 255)):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (320, 38), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, 2)
    return img


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    rows = []
    with torch.no_grad():
        for f in CASES:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()

            O = np.clip(If - R[:, :, None], 0, 255).astype(np.uint8)
            # 对比度恢复（k=21, λ=0.5，比最优 λ=0.3 更明显，便于观察）
            O2 = contrast_restore(O, R, 0.5, 21).astype(np.uint8)

            p_in = psnr(I[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])
            p1 = psnr(O[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])
            p2 = psnr(O2[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])

            # 反射区局部对比度
            gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            m = np.abs(gi - gt) > 8
            sd = lambda g: float(np.sqrt(max(cv2.blur(g * g, (15, 15)).mean()
                                            - cv2.blur(g, (15, 15)).mean() ** 2, 0)))
            o1g = cv2.cvtColor(O, cv2.COLOR_BGR2GRAY).astype(np.float32)
            o2g = cv2.cvtColor(O2, cv2.COLOR_BGR2GRAY).astype(np.float32)

            print(f"{f}  输入{p_in:.2f}  v3 {p1:.2f}  v3+对比度 {p2:.2f}")

            cells = [
                lab(I, f"{f} 输入 {p_in:.2f}"),
                lab(O, f"v3 {p1:.2f}"),
                lab(O2, f"v3+对比度恢复 {p2:.2f}", (120, 255, 120)),
                lab(T, "真值"),
            ]
            s = 0.46
            cells = [cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for c in cells]
            w = min(c.shape[1] for c in cells)
            rows.append(np.hstack([c[:, :w] for c in cells]))

    if rows:
        grid = np.vstack(rows)
        imwrite_cn(os.path.join(OUT, "contrast_restore_compare.png"), grid)
        print("\n已写 contrast_restore_compare.png", grid.shape)


if __name__ == "__main__":
    main()