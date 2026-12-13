# -*- coding: utf-8 -*-
"""乙方案 v3 最终结果可视化：输入 / v3 输出 / 真值 / 反射层 R̂"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CROP = 4


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt, color=(255, 255, 255)):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (260, 36), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
    return img


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    recs = []
    with torch.no_grad():
        for f in vf:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            c = net(X)
            R = build_reflection(c, Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
            O = np.clip(If - R[:, :, None], 0, 255).astype(np.uint8)
            p0 = psnr(I[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])
            p1 = psnr(O[CROP:-CROP, CROP:-CROP], T[CROP:-CROP, CROP:-CROP])
            recs.append((p1 - p0, p0, f, I, O, T, R))

    recs.sort(key=lambda x: -x[0])
    print("改善最大 6 张：")
    for d, p0, f, *_ in recs[:6]:
        print(f"  {f}  {p0:.2f} -> {p0 + d:.2f}  ({d:+.2f})")
    bad = [r for r in recs if r[0] < -0.1]
    print(f"变差 {len(bad)} 张，最差：")
    for d, p0, f, *_ in sorted(bad)[:4]:
        print(f"  {f}  {p0:.2f} -> {p0 + d:.2f}  ({d:+.2f})")

    rows = []
    for d, p0, f, I, O, T, R in recs[:4]:
        heat = np.clip(R * 6, 0, 40)
        heat = (heat / 40 * 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        cells = [lab(I, f"{f} 输入 {p0:.2f}"),
                 lab(O, f"乙v3 {p0 + d:.2f}", (120, 255, 120)),
                 lab(T, "真值"),
                 lab(heat, f"R\u0302 均值{R.mean():.1f}")]
        s = 0.43
        cells = [cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for c in cells]
        rows.append(np.hstack(cells))

    w = min(r.shape[1] for r in rows)
    grid = np.vstack([r[:, :w] for r in rows])
    imwrite_cn(os.path.join(OUT, "coefnet_v3_result.png"), grid)
    print("已写 coefnet_v3_result.png", grid.shape)


if __name__ == "__main__":
    main()