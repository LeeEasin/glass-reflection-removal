# -*- coding: utf-8 -*-
"""可视化 RefNet 学到的反射层：确认它真的是"空间变化"，不是常数"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refnet_train import RefNet, DEV, imread_cn

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\refnet_pilot.pth"


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (230, 34), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return img


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = RefNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    files = ["val_0015.jpg", "val_0024.jpg", "val_0010.jpg", "val_0006.jpg"]
    rows = []
    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        X = torch.from_numpy(I.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(DEV)
        with torch.no_grad():
            R = net(X)[0, 0].cpu().numpy()
        O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255).astype(np.uint8)

        # 热图：反射层 R̂（放大 6 倍便于观察，因为均值只有 1.2 灰阶）
        heat = np.clip(R * 6, 0, 30)
        heat = (heat / 30 * 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

        p_in = psnr(I, T)
        p_out = psnr(O, T)
        cells = [
            lab(I, f"{f} 输入 {p_in:.2f}"),
            lab(O, f"RefNet {p_out:.2f}"),
            lab(T, "真值"),
            lab(heat, f"R̂ 均值{R.mean():.2f}"),
        ]
        s = 0.45
        cells = [cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for c in cells]
        rows.append(np.hstack(cells))

    grid = np.vstack(rows)
    imwrite_cn(os.path.join(OUT, "refnet_result.png"), grid)
    print("已写 refnet_result.png", grid.shape)


if __name__ == "__main__":
    main()