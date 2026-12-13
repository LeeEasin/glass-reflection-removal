# -*- coding: utf-8 -*-
"""
v5c 是否"过度模糊"：量化反射区的高频能量，并给出不同锐基强度的对比

方法：
  1. 对 3 张图，在反射区（|I−T|>15）计算 |∇O| 均值：
     输入 / v5b / v5c / 真值，看 v5c 是否低于真值（过度平滑）
  2. 生成 v5c 强度 s = 1.0 / 0.7 / 0.4 的局部对比图（s 缩放锐基修正 δ）
输出 结果/审计/v5c_sharp.txt、v5c_strength.png
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, VIN, VGT, DEV, psnr as _p
from coefnet_v5_train import psnr_ab
from coefnet_v5c_train import CoefNetV5C, multiscale6

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CASES = ["val_0024.jpg", "val_0064.jpg", "val_0029.jpg"]
S = 512


def gradmag(x):
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def main():
    net = CoefNetV5C().to(DEV)
    net.thin.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5c_thin.pth"),
                                        map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "v5c_sharp.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 66)
    P("v5c 高频能量检查（反射区，|∇O| 均值）")
    P("=" * 66)
    P(f"{'文件':14s} {'输入':>8s} {'v5b':>8s} {'v5c':>8s} {'真值':>8s}   v5c/真值")
    rows = []
    for f in CASES:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        h, w = I.shape[:2]
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        b6 = torch.from_numpy(multiscale6(gray)[None]).float().to(DEV)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        with torch.no_grad():
            Rb = net.base(X, b6[:, 2:].contiguous())
            Rt = net.thin(X)
            H, W = h, w
            dt = F.interpolate(Rt, size=(H, W), mode="bilinear", align_corners=False)
            dt = dt.view(1, 3, 2, H, W)
            Rthin = (dt * b6[:, None, :2]).sum(2)
        Ob = np.clip(I32 - Rb[0].permute(1, 2, 0).cpu().numpy(), 0, 255)
        Oc = np.clip(I32 - (Rb + Rthin)[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

        mask = np.abs(I32 - T32).mean(2) > 15
        gi = gradmag(cv2.cvtColor(I32.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32))
        gb = gradmag(cv2.cvtColor(Ob.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32))
        gc = gradmag(cv2.cvtColor(Oc.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32))
        gt = gradmag(cv2.cvtColor(T.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32))
        v = [float(g[mask].mean()) for g in (gi, gb, gc, gt)]
        P(f"{f:14s} {v[0]:8.2f} {v[1]:8.2f} {v[2]:8.2f} {v[3]:8.2f}   {v[2]/max(v[3],1e-6):.2f}")
        rows.append((f, I32, T32, Rb, Rthin))

    # 强度对比图
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)
    for f, I32, T32, Rb, Rthin in rows:
        h, w = I32.shape[:2]
        Dm = np.abs(I32 - T32).mean(2)
        best, pos = -1, (0, 0)
        for y in range(0, h - S + 1, 64):
            for x in range(0, w - S + 1, 64):
                v = float(Dm[y:y + S, x:x + S].mean())
                if v > best:
                    best, pos = v, (y, x)
        y0, x0 = pos
        Tp = T32[y0:y0 + S, x0:x0 + S].astype(np.float64)
        panels = [(I32, "输入")]
        for s in (0.0, 0.4, 0.7, 1.0):
            O = np.clip(I32 - (Rb + s * Rthin)[0].permute(1, 2, 0).cpu().numpy(), 0, 255)
            panels.append((O, f"锐基 s={s:.1f}"))
        panels.append((T32, "真值"))
        canvas = Image.new("RGB", (S * len(panels) + 10 * (len(panels) - 1), S + 40), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(panels):
            patch = np.clip(im[y0:y0 + S, x0:x0 + S], 0, 255).astype(np.uint8)
            p = psnr_ab(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)), (j * (S + 10), 32))
            dr.text((j * (S + 10) + 6, 6), f"{lb}  {p:.2f}dB" if lb != "真值" else lb,
                    fill="black", font=font)
        path = os.path.join(OUT, "v5c_strength_" + f.replace(".jpg", "") + ".png")
        canvas.save(path)
        P(f"强度对比图：{path}")
    log.close()


if __name__ == "__main__":
    main()
