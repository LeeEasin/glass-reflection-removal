# -*- coding: utf-8 -*-
"""
v3 vs v4 对比图：输入 / v3 / v4 / 真值 / 误差图

选图策略：
  - v3 减过头最严重的（用户眼中的"深色块"）
  - 反射最强的典型样本
  - 改善最大的样本

输出 结果/审计/v3_vs_v4_compare.png
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v4_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W3 = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
W4 = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v4.pth"
CROP = 4

# 前三个是 v3 减过头最严重的（即"深色块"），后两个是改善最大的
CASES = ["val_0267.jpg", "val_0015.jpg", "val_0261.jpg", "val_0029.jpg", "val_0035.jpg"]


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt, color=(255, 255, 255)):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (300, 38), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2)
    return img


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def load(path):
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
    net.eval()
    return net


def run(net, I):
    If = I.astype(np.float32)
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
    O = np.clip(If - R[:, :, None], 0, 255).astype(np.uint8)
    return O, R


def main():
    n3, n4 = load(W3), load(W4)
    rows = []
    for f in CASES:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            print("跳过", f)
            continue
        O3, R3 = run(n3, I)
        O4, R4 = run(n4, I)

        p_in = psnr(I[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])
        p3 = psnr(O3[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])
        p4 = psnr(O4[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])

        # 反射区内的减过量（正=减过头）
        gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
        m = np.abs(gi - gt) > 8
        o4g = cv2.cvtColor(O4, cv2.COLOR_BGR2GRAY).astype(np.float32)
        over4 = float(gt[m].mean() - o4g[m].mean()) if m.sum() > 2000 else 0.0

        # 误差图：O - T，放大 4 倍，蓝=偏暗 红=偏亮
        err = o4g - gt
        heat = np.clip(err * 4 + 128, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

        cells = [
            lab(I, f"{f} 输入 {p_in:.2f}"),
            lab(O3, f"v3 {p3:.2f} (+{p3 - p_in:.2f})"),
            lab(O4, f"v4 {p4:.2f} (+{p4 - p_in:.2f})", (120, 255, 120)),
            lab(T, "真值"),
            lab(heat, f"v4误差 (减过量{over4:+.1f})"),
        ]
        s = 0.38
        cells = [cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for c in cells]
        w = min(c.shape[1] for c in cells)
        rows.append(np.hstack([c[:, :w] for c in cells]))
        print(f"{f}  输入{p_in:.2f}  v3 {p3:.2f}  v4 {p4:.2f}  减过量{over4:+.2f}")

    if rows:
        grid = np.vstack(rows)
        imwrite_cn(os.path.join(OUT, "v3_vs_v4_compare.png"), grid)
        print("\n已写 v3_vs_v4_compare.png", grid.shape)


if __name__ == "__main__":
    main()