# -*- coding: utf-8 -*-
"""看清"深色块"：导出典型样本的 输入/输出/真值/亮度误差图"""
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

CASES = ["val_0267.jpg", "val_0015.jpg", "val_0035.jpg"]


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (270, 36), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    rows = []
    with torch.no_grad():
        for f in CASES:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
            O = np.clip(If - R[:, :, None], 0, 255).astype(np.uint8)

            # 亮度误差图：O - T（正=偏亮，负=偏暗）
            og = cv2.cvtColor(O, cv2.COLOR_BGR2GRAY).astype(np.float32)
            tg = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            ig = gray
            err = og - tg
            # 放大 4 倍映射：蓝=偏暗，红=偏亮
            heat = np.clip(err * 4 + 128, 0, 255).astype(np.uint8)
            heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

            # R̂ 图
            rh = np.clip(R * 5, 0, 35)
            rh = (rh / 35 * 255).astype(np.uint8)
            rh = cv2.applyColorMap(rh, cv2.COLORMAP_INFERNO)

            cells = [lab(I, f"{f} 输入"),
                     lab(O, "v3 输出"),
                     lab(T, "真值"),
                     lab(heat, f"O-T 误差 (均值{err.mean():+.1f})"),
                     lab(rh, f"R\u0302 (均值{R.mean():.1f})")]
            s = 0.42
            cells = [cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for c in cells]
            rows.append(np.hstack(cells))

    w = min(r.shape[1] for r in rows)
    grid = np.vstack([r[:, :w] for r in rows])
    imwrite_cn(os.path.join(OUT, "v3_dark_cases.png"), grid)
    print("已写 v3_dark_cases.png", grid.shape)


if __name__ == "__main__":
    main()