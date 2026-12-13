# -*- coding: utf-8 -*-
"""展示 P7 第一版（低频替换）失败的具体表现"""
import os
import sys
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)
from probe_lowfreq_replace import lowfreq_replace

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"

CASES = [("val_0029.jpg", 600, 0, 424, 340), ("val_0035.jpg", 580, 0, 444, 340)]
_FONT = r"C:\Windows\Fonts\msyh.ttc"
SIGMA = 120      # 训练集"最优"（仍为负增益）


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt, color=(255, 255, 255)):
    h, w = img.shape[:2]
    bar = 40
    canvas = np.zeros((h + bar, w, 3), dtype=np.uint8)
    canvas[bar:] = img
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(_FONT, 23)
    except Exception:
        font = ImageFont.load_default()
    dr.text((8, 7), txt, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    rows = []
    with torch.no_grad():
        for f, cx, cy, cw, ch in CASES:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()

            O = np.clip(If - R[:, :, None], 0, 255)
            O7 = lowfreq_replace(O, I, R, SIGMA)       # 失败版

            def crop(img):
                a = np.clip(img, 0, 255).astype(np.uint8)
                return cv2.resize(a[cy:cy + ch, cx:cx + cw], None, fx=1.45, fy=1.45,
                                  interpolation=cv2.INTER_CUBIC)

            p_in = psnr(I[cy:cy + ch, cx:cx + cw], T[cy:cy + ch, cx:cx + cw])
            p3 = psnr(np.clip(O, 0, 255)[cy:cy + ch, cx:cx + cw], T[cy:cy + ch, cx:cx + cw])
            p7 = psnr(np.clip(O7, 0, 255)[cy:cy + ch, cx:cx + cw], T[cy:cy + ch, cx:cx + cw])
            print(f"{f} 局部: 输入 {p_in:.2f}  v3 {p3:.2f}  P7低频替换 {p7:.2f}")

            cells = [
                lab(crop(I), f"{f} 原图 {p_in:.1f}"),
                lab(crop(O), f"v3 去反射 {p3:.1f}", (140, 255, 140)),
                lab(crop(O7), f"P7 低频替换 {p7:.1f}", (255, 140, 140)),
                lab(crop(T), "真值"),
            ]
            w = min(c.shape[1] for c in cells)
            rows.append(np.hstack([c[:, :w] for c in cells]))

    w = min(r.shape[1] for r in rows)
    grid = np.vstack([r[:, :w] for r in rows])
    imwrite_cn(os.path.join(OUT, "p7_failed_compare.png"), grid)
    print("已写 p7_failed_compare.png", grid.shape)


if __name__ == "__main__":
    main()