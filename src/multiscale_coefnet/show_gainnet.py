# -*- coding: utf-8 -*-
"""
GainNet 对比图：输入 / 真值 / v3 / v3+固定λ=0.5 / v3+GainNet
选 2 张强档图（输入 PSNR < 24）+ 局部放大，中文标签用 PIL。
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gainnet_train import (GainResNet, DEV, build_gain_input, apply_gain, CROP_EVAL)
from probe_contrast_restore import contrast_restore
from PIL import Image, ImageDraw, ImageFont

CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
VGT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\gainnet.pth"


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = GainResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))

    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
    picked = 0
    for f in vf:
        if picked >= 2:
            break
        I = imread_cn(os.path.join(CACHE, "val_input", f))
        O = imread_cn(os.path.join(CACHE, "val_out", f))
        Rq = cv2.imdecode(np.fromfile(os.path.join(CACHE, "val_R", f), dtype=np.uint8), -1)
        T = imread_cn(os.path.join(VGT, f))
        if I is None or O is None or Rq is None or T is None or I.shape != T.shape:
            continue
        Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
        Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
        if psnr(Ic, Tc) >= 24:
            continue
        picked += 1

        Of = O.astype(np.float32)
        R = Rq.astype(np.float32) / 5.0
        Ofix = contrast_restore(Of, R, 0.5, 21)

        Ot = torch.from_numpy(Of.transpose(2, 0, 1)[None]).to(DEV)
        Rt = torch.from_numpy(R[None][None]).to(DEV)
        with torch.no_grad():
            x, mu = build_gain_input(Ot, Rt)
            a = net(x)
            O2, g = apply_gain(a, Ot, mu)
            Ogn = O2[0].cpu().numpy().transpose(1, 2, 0)
            gimg = g[0, 0].cpu().numpy()

        # 局部 512（选 R 最大的区域中心）
        h, w = Of.shape[:2]
        s = 512
        rs = cv2.resize(R, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        gy, gx = np.unravel_index(np.argmax(rs), rs.shape)
        y0 = int(np.clip(gy * 8 - s // 2, 0, h - s))
        x0 = int(np.clip(gx * 8 - s // 2, 0, w - s))

        imgs = [I, T, O, Ofix, Ogn]
        labels = ["输入", "真值", "v3", "v3+固定λ0.5", "v3+GainNet"]
        Tp = T[y0:y0 + s, x0:x0 + s].astype(np.float64)
        canvas = Image.new("RGB", (s * 3 + 20, s * 2 + 100), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(zip(imgs, labels)):
            r, c = divmod(j, 3)
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(patch), (c * (s + 10), r * (s + 30) + 40))
            dr.text((c * (s + 10) + 8, r * (s + 30) + 12), f"{lb}  {p:.1f}dB", fill="black", font=font)
        # 增益图小图
        gs = 160
        gn8 = cv2.resize(gimg, (gs, gs))
        gn8 = np.uint8(255 * np.clip((gn8 - 1.0) / 1.0, 0, 1))
        gn8 = cv2.applyColorMap(gn8, cv2.COLORMAP_JET)
        canvas.paste(Image.fromarray(gn8), (s * 2 + 10 - gs - 10, s + 40 + (s - gs)))
        dr.text((s * 2 + 10 - gs - 10, s + 30 + (s - gs) - 24), "GainNet 增益图 g∈[1,2]", fill="black", font=font)
        dr.text((10, 8), f"{f}  局部512  反射最强区域", fill="black", font=font)
        path = os.path.join(OUT, f"gainnet_compare_{picked - 1}.png")
        canvas.save(path)
        print(f"对比图：{path}  全图PSNR  v3 {psnr(O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc):.2f} "
              f"固定λ {psnr(Ofix[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc):.2f} "
              f"GainNet {psnr(Ogn[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc):.2f}", flush=True)


if __name__ == "__main__":
    main()
