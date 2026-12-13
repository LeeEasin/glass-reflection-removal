# -*- coding: utf-8 -*-
"""v5f（1/128 网格）全量评测，与 v5c（1/64）逐图对比"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, VIN, VGT, DEV
from coefnet_v5_train import psnr_ab
from coefnet_v5c_train import CoefNetV5C, multiscale6
from coefnet_v5f_train import CoefNetV5F

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CROP = 4
SHOW = ("val_0024.jpg", "val_0064.jpg")


def main():
    nc = CoefNetV5C().to(DEV)
    nc.thin.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5c_thin.pth"),
                                       map_location=DEV, weights_only=True))
    nc.eval()
    nf = CoefNetV5F().to(DEV)
    nf.thin.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5f_thin.pth"),
                                       map_location=DEV, weights_only=True))
    nf.eval()

    log = open(os.path.join(OUT, "eval_v5f.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, c_l, f_l = [], [], []
    keep = {}
    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            I32 = I.astype(np.float32)
            gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
            b6 = torch.from_numpy(multiscale6(gray)[None]).float().to(DEV)
            X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Rc = nc(X, b6)[0].permute(1, 2, 0).cpu().numpy()
            Rf = nf(X, b6)[0].permute(1, 2, 0).cpu().numpy()
            Oc = np.clip(I32 - Rc, 0, 255)
            Of = np.clip(I32 - Rf, 0, 255)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            base_l.append(psnr_ab(I32[CROP:-CROP, CROP:-CROP], Tc))
            c_l.append(psnr_ab(Oc[CROP:-CROP, CROP:-CROP], Tc))
            f_l.append(psnr_ab(Of[CROP:-CROP, CROP:-CROP], Tc))
            if f in SHOW:
                keep[f] = (I32, T.astype(np.float32), Oc, Of)
            if (k + 1) % 60 == 0:
                P(f"  {k + 1}/{len(vf)} …")

    base, c, fv = np.array(base_l), np.array(c_l), np.array(f_l)
    strong = base < 24
    d = fv - c
    P("=" * 66)
    P("v5f（1/128 网格）vs v5c（1/64 网格），val_300")
    P("=" * 66)
    P(f"输入基线 : {base.mean():.3f}")
    P(f"v5c      : {c.mean():.3f}  ({c.mean() - base.mean():+.3f})  强档 {c[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5f      : {fv.mean():.3f}  ({fv.mean() - base.mean():+.3f})  强档 {fv[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5f-v5c  : {d.mean():+.3f}   涨 {int((d > 0.1).sum())} / 平 {int((np.abs(d) <= 0.1).sum())} / 降 {int((d < -0.1).sum())}")

    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)
    for f, (I32, T32, Oc, Of) in keep.items():
        s = 512
        h, w = I32.shape[:2]
        Dm = np.abs(I32 - T32).mean(2)
        best, pos = -1, (0, 0)
        for y in range(0, h - s + 1, 64):
            for x in range(0, w - s + 1, 64):
                v = float(Dm[y:y + s, x:x + s].mean())
                if v > best:
                    best, pos = v, (y, x)
        y0, x0 = pos
        Tp = T32[y0:y0 + s, x0:x0 + s].astype(np.float64)
        panels = [(I32, "输入"), (Oc, "v5c"), (Of, "v5f"), (T32, "真值")]
        canvas = Image.new("RGB", (s * 4 + 30, s + 70), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(panels):
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr_ab(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)),
                         (j * (s + 10), 40))
            dr.text((j * (s + 10) + 8, 10),
                    f"{lb}  {p:.2f}dB" if lb != "真值" else lb,
                    fill="black", font=font)
        path = os.path.join(OUT, "v5f_vs_v5c_" + f.replace(".jpg", "") + ".png")
        canvas.save(path)
        P(f"对比图：{path}")
    log.close()


if __name__ == "__main__":
    main()
