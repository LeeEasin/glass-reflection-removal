# -*- coding: utf-8 -*-
"""
单张快测：P7 修正版的三种实现（Q1 inpaint / Q2 限幅归一化卷积 / Q3 泊松融合）

只跑 val_0029 和 val_0035 两张，GPU 被训练占用时也能很快出结果。
输出对比图 结果/审计/p7_v2_compare.png
"""
import os
import sys
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)
from probe_lowfreq_v2 import q1_inpaint_lowfreq, q2_normconv_clip, q3_seamless

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CASES = [("val_0029.jpg", 600, 0, 424, 340), ("val_0035.jpg", 580, 0, 444, 340)]
_FONT = r"C:\Windows\Fonts\msyh.ttc"


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt, color=(255, 255, 255)):
    h, w = img.shape[:2]
    bar = 38
    canvas = np.zeros((h + bar, w, 3), dtype=np.uint8)
    canvas[bar:] = img
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(_FONT, 21)
    except Exception:
        font = ImageFont.load_default()
    dr.text((6, 6), txt, font=font, fill=(color[2], color[1], color[0]))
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

            o1, _, _ = q1_inpaint_lowfreq(O, R, 80)
            o2, _, _ = q2_normconv_clip(O, R, 80, 20.0)
            o3 = q3_seamless(O, R)

            def crop(img):
                a = np.clip(img, 0, 255).astype(np.uint8)
                return cv2.resize(a[cy:cy + ch, cx:cx + cw], None, fx=1.4, fy=1.4,
                                  interpolation=cv2.INTER_CUBIC)

            def p(a):
                return psnr(np.clip(a, 0, 255)[cy:cy + ch, cx:cx + cw],
                            T[cy:cy + ch, cx:cx + cw])

            p_in, p3, p1, p2, p33 = p(I), p(O), p(o1), p(o2), p(o3)
            print(f"{f}: 输入{p_in:.1f} v3 {p3:.1f} | Q1 {p1:.1f} Q2 {p2:.1f} Q3 {p33:.1f}")

            cells = [
                lab(crop(I), f"{f} 原图 {p_in:.1f}"),
                lab(crop(O), f"v3 {p3:.1f}", (140, 255, 140)),
                lab(crop(o1), f"Q1 inpaint低频 {p1:.1f}"),
                lab(crop(o2), f"Q2 归一化卷积 {p2:.1f}"),
                lab(crop(o3), f"Q3 泊松融合 {p33:.1f}"),
                lab(crop(T), "真值"),
            ]
            w = min(c.shape[1] for c in cells)
            rows.append(np.hstack([c[:, :w] for c in cells]))

    w = min(r.shape[1] for r in rows)
    grid = np.vstack([r[:, :w] for r in rows])
    imwrite_cn(os.path.join(OUT, "p7_v2_compare.png"), grid)
    print("已写 p7_v2_compare.png", grid.shape)


if __name__ == "__main__":
    main()