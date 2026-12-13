# -*- coding: utf-8 -*-
"""v5c（锐基修正）全量评测 + 4 联对比图（输入 / v5b / v5c / 真值）"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, VIN, VGT
from coefnet_v5_train import psnr_ab
from coefnet_v5c_train import CoefNetV5C, multiscale6
from coefnet_v3_train import DEV

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CROP = 4
SHOW = ("val_0024.jpg", "val_0064.jpg", "val_0029.jpg")


def main():
    s_thin = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    tag = "v5c" if s_thin == 1.0 else f"v5c_s{int(s_thin * 10)}"
    net = CoefNetV5C().to(DEV)
    net.thin.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5c_thin.pth"),
                                        map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, f"eval_{tag}.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 62)
    P(f"v5c 全量评测（锐基强度 s={s_thin:.1f}）")
    P("=" * 62)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v5b_l, v5c_l = [], [], []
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

            R5b = net.base(X, b6[:, 2:].contiguous())
            dthin = net.thin(X)
            du = F.interpolate(dthin, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, 2, h, w)
            Rthin = (du * b6[:, None, :2]).sum(2)
            R5c = R5b + s_thin * Rthin
            O5b = np.clip(I32 - R5b[0].permute(1, 2, 0).cpu().numpy(), 0, 255)
            O5c = np.clip(I32 - R5c[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

            T32 = T.astype(np.float32)
            Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)
            base_l.append(psnr_ab(I32[CROP:-CROP, CROP:-CROP], Tc))
            v5b_l.append(psnr_ab(O5b[CROP:-CROP, CROP:-CROP], Tc))
            v5c_l.append(psnr_ab(O5c[CROP:-CROP, CROP:-CROP], Tc))
            if f in SHOW:
                keep[f] = (I32, T32, O5b, O5c)
            if (k + 1) % 60 == 0:
                P(f"  {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    v5b = np.array(v5b_l)
    v5c = np.array(v5c_l)
    strong = base < 24
    d = v5c - v5b
    P(f"\n输入基线 : {base.mean():.3f}")
    P(f"v5b      : {v5b.mean():.3f}  ({v5b.mean() - base.mean():+.3f})  强档 {v5b[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5c      : {v5c.mean():.3f}  ({v5c.mean() - base.mean():+.3f})  强档 {v5c[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5c 相对 v5b: {d.mean():+.3f}   涨 {int((d > 0.1).sum())} / 平 {int((np.abs(d) <= 0.1).sum())} / 降 {int((d < -0.1).sum())}")

    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)
    for f, (I32, T32, O5b, O5c) in keep.items():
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
        panels = [(I32, "输入"), (O5b, "v5b"), (O5c, f"{tag}"), (T32, "真值")]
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
        path = os.path.join(OUT, "v5c_vs_v5b_" + f.replace(".jpg", "") + ".png")
        canvas.save(path)
        P(f"对比图：{path}")
    log.close()


if __name__ == "__main__":
    main()
