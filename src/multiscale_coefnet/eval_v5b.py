# -*- coding: utf-8 -*-
"""
v5b（续训版）全量评测 + 对比图

对照：输入基线 / v3 / v5b（ep16）
并出 val_0024、val_0064 的 4 联图（输入/真值/v3/v5b）。
输出 结果/审计/eval_v5b.txt、v5b_vs_v3_{图名}.png
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, imread_cn, multiscale_basis
from coefnet_v5_train import CorrNet, psnr_ab

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CROP = 4
SIGMAS = (8, 16, 32, 64)
SHOW = ("val_0024.jpg", "val_0064.jpg")


def main():
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()
    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                    map_location=DEV, weights_only=True))
    corr.eval()

    log = open(os.path.join(OUT, "eval_v5b.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 66)
    P("v5b（续训 ep16）全量评测")
    P("=" * 66)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l, v5_l = [], [], []
    keep = {}
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        h, w = I.shape[:2]
        I32 = I.astype(np.float32)
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            a = net3(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            R3 = (au * Bs).sum(1, keepdim=True).repeat(1, 3, 1, 1)
            d = corr(X)
            du = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, len(SIGMAS), h, w)
            R5 = ((au[:, None] + du) * Bs[:, None]).sum(2)
        O3 = np.clip(I32 - R3[0].permute(1, 2, 0).cpu().numpy(), 0, 255)
        O5 = np.clip(I32 - R5[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

        T32 = T.astype(np.float32)
        Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)
        base_l.append(psnr_ab(I32[CROP:-CROP, CROP:-CROP], Tc))
        v3_l.append(psnr_ab(O3[CROP:-CROP, CROP:-CROP], Tc))
        v5_l.append(psnr_ab(O5[CROP:-CROP, CROP:-CROP], Tc))
        if f in SHOW:
            keep[f] = (I32, T32, O3, O5)
        if (k + 1) % 60 == 0:
            P(f"  {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    v3 = np.array(v3_l)
    v5 = np.array(v5_l)
    strong = base < 24
    d = v5 - v3
    P(f"\n输入基线 : {base.mean():.3f}")
    P(f"v3       : {v3.mean():.3f}  ({v3.mean() - base.mean():+.3f})  强档 {v3[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5b      : {v5.mean():.3f}  ({v5.mean() - base.mean():+.3f})  强档 {v5[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5b 相对 v3: {d.mean():+.3f}   涨 {int((d > 0.1).sum())} / 平 {int((np.abs(d) <= 0.1).sum())} / 降 {int((d < -0.1).sum())}")
    P(f"对照：v5（12 epoch）32.239（+3.175）")

    # ---------- 对比图 ----------
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
    for f, (I32, T32, O3, O5) in keep.items():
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
        panels = [(I32, "输入"), (T32, "真值"), (O3, "v3"), (O5, "v5b（续训 ep16）")]
        canvas = Image.new("RGB", (s * 4 + 30, s + 70), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(panels):
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr_ab(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)),
                         (j * (s + 10), 40))
            dr.text((j * (s + 10) + 8, 10), f"{lb}  {p:.2f}dB", fill="black", font=font)
        path = os.path.join(OUT, "v5b_vs_v3_" + f.replace(".jpg", "") + ".png")
        canvas.save(path)
        P(f"对比图：{path}")
    log.close()


if __name__ == "__main__":
    main()
