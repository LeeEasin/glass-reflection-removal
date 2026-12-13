# -*- coding: utf-8 -*-
"""最终效果三联图：输入 / v5b 结果 / 真值（4 个案例，局部放大）"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, imread_cn, multiscale_basis, VIN, VGT
from coefnet_v5_train import CorrNet, psnr_ab

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CASES = ["val_0024.jpg", "val_0064.jpg", "val_0029.jpg"]
S = 480
CROP = 4


def main():
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()
    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                    map_location=DEV, weights_only=True))
    corr.eval()

    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)
    rows = []
    for f in CASES:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        h, w = I.shape[:2]
        I32 = I.astype(np.float32)
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            a = net3(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            d = corr(X)
            du = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, 4, h, w)
            R = ((au[:, None] + du) * Bs[:, None]).sum(2)
        O = np.clip(I32 - R[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

        T32 = T.astype(np.float32)
        Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)
        p_in = psnr_ab(I32[CROP:-CROP, CROP:-CROP], Tc)
        p_out = psnr_ab(O[CROP:-CROP, CROP:-CROP], Tc)

        # 反射最强 512 窗口
        Dm = np.abs(I32 - T32).mean(2)
        best, pos = -1, (0, 0)
        s0 = 512
        for y in range(0, h - s0 + 1, 64):
            for x in range(0, w - s0 + 1, 64):
                v = float(Dm[y:y + s0, x:x + s0].mean())
                if v > best:
                    best, pos = v, (y, x)
        y0, x0 = pos
        tp = T32[y0:y0 + s0, x0:x0 + s0].astype(np.float64)

        def cut(im):
            p = np.clip(im[y0:y0 + s0, x0:x0 + s0], 0, 255).astype(np.uint8)
            return cv2.resize(p, (S, S))

        rows.append(dict(
            f=f,
            imgs=[("输入", cut(I32), psnr_ab(I32[y0:y0+s0, x0:x0+s0], tp)),
                  ("v5b 结果", cut(O), psnr_ab(O[y0:y0+s0, x0:x0+s0], tp)),
                  ("真值", cut(T32), 99.0)],
            p_in=p_in, p_out=p_out,
        ))

    # 拼图：4 行 × 3 列
    gap, top = 10, 54
    Wc = 3 * (S + gap) + gap
    Hc = top + len(rows) * (S + top + gap)
    canvas = Image.new("RGB", (Wc, Hc), "white")
    dr = ImageDraw.Draw(canvas)
    dr.text((gap, 10), "输入 / v5b 结果 / 真值（局部为反射最强区域，标注该区域 PSNR）",
            fill="black", font=font)
    for ri, r in enumerate(rows):
        y = top + ri * (S + top + gap)
        dr.text((gap, y - 26),
                f"{r['f']}   全图：输入 {r['p_in']:.2f} dB → 输出 {r['p_out']:.2f} dB "
                f"({r['p_out'] - r['p_in']:+.2f})", fill="black", font=font)
        for ci, (lb, im, p) in enumerate(r["imgs"]):
            x = gap + ci * (S + gap)
            canvas.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), (x, y))
            dr.text((x + 6, y + 4), f"{lb}  {p:.2f} dB" if lb != "真值" else lb,
                    fill="yellow" if lb != "真值" else "white", font=font)
    path = os.path.join(OUT, "final_compare.png")
    canvas.save(path)
    print("saved", path)
    for r in rows:
        print(r["f"], "全图", round(r["p_in"], 2), "->", round(r["p_out"], 2))


if __name__ == "__main__":
    main()
