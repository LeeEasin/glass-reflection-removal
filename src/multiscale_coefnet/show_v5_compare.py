# -*- coding: utf-8 -*-
"""
新网络（v5：v3 + 彩色修正）vs v3 的视觉对比

对每张图输出 4 联：输入 / 真值 / v3 / v5，裁在"反射最强"的 512×512 区域，
每格标该区域的 PSNR（全通道）。选图：
  val_0024 —— 用户指出"反射基本没去掉"的那张
  val_0064 —— 输入最差（17.8 dB）
  val_0029 —— 强反射典型
  val_0001 —— 普通/弱反射，检查有没有被改坏

输出 结果/审计/v5_vs_v3_{图名}.png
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

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
W_V3 = os.path.join(WDIR, "coefnet_v3.pth")
W_V5 = os.path.join(WDIR, "coefnet_v5_corr.pth")

CASES = ["val_0024.jpg", "val_0064.jpg", "val_0029.jpg", "val_0001.jpg"]
SIGMAS = (8, 16, 32, 64)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


class CorrNet(torch.nn.Module):
    """与 coefnet_v5_train.py 完全一致的修正网络结构"""

    def __init__(self, nscale=len(SIGMAS)):
        super().__init__()
        from torchvision import models
        import torch.nn as nn
        bb = models.resnet18(weights=None)
        self.c1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)
        self.c3 = bb.layer2
        self.c4 = bb.layer3
        self.c5 = bb.layer4
        self.up = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
        )
        self.head = nn.Conv2d(256, 3 * nscale, 1)

    def forward(self, x):
        h = self.c1(x)
        h = self.c2(h)
        h = self.c3(h)
        h = self.c4(h)
        h = self.c5(h)
        h = self.up(h)
        return self.head(h)


def main():
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)

    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(W_V3, map_location=DEV, weights_only=True))
    net3.eval()

    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(W_V5, map_location=DEV, weights_only=True))
    corr.eval()

    log = open(os.path.join(OUT, "v5_vs_v3.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 70)
    P("v5（v3+彩色修正） vs v3 视觉对比")
    P("=" * 70)

    for ci, f in enumerate(CASES):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None:
            P(f"跳过 {f}（读取失败）")
            continue
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        h, w = I.shape[:2]
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)

        with torch.no_grad():
            # v3
            a = net3(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            R3 = (au * Bs).sum(1, keepdim=True).repeat(1, 3, 1, 1)
            # v5
            d = corr(X)
            du = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, len(SIGMAS), h, w)
            coef = au[:, None] + du
            R5 = (coef * Bs[:, None]).sum(2)
        O3 = np.clip(I32 - R3[0].permute(1, 2, 0).cpu().numpy(), 0, 255)
        O5 = np.clip(I32 - R5[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

        # 全图官方口径
        p_base = psnr(I32[4:-4, 4:-4], T32[4:-4, 4:-4])
        p3 = psnr(O3[4:-4, 4:-4], T32[4:-4, 4:-4])
        p5 = psnr(O5[4:-4, 4:-4], T32[4:-4, 4:-4])
        P(f"{f}  全图：输入 {p_base:.2f} / v3 {p3:.2f} / v5 {p5:.2f}  ({p5 - p3:+.2f})")

        # 反射最强 512 窗口
        s = 512
        Dm = np.abs(I32 - T32).mean(2)
        best, pos = -1, (0, 0)
        for y in range(0, h - s + 1, 64):
            for x in range(0, w - s + 1, 64):
                v = float(Dm[y:y + s, x:x + s].mean())
                if v > best:
                    best, pos = v, (y, x)
        y0, x0 = pos
        Tp = T32[y0:y0 + s, x0:x0 + s].astype(np.float64)

        panels = [(I32, "输入"), (T32, "真值"), (O3, "v3（灰阶 1/64）"), (O5, "v5（+彩色修正 1/16）")]
        canvas = Image.new("RGB", (s * 4 + 30, s + 70), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(panels):
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr(patch.astype(np.float64), Tp)                 # PSNR 与通道顺序无关
            patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)     # 显示时 BGR→RGB
            canvas.paste(Image.fromarray(patch_rgb), (j * (s + 10), 40))
            dr.text((j * (s + 10) + 8, 10), f"{lb}  {p:.2f}dB", fill="black", font=font)
        path = os.path.join(OUT, "v5_vs_v3_" + f.replace(".jpg", "") + ".png")
        canvas.save(path)
        P(f"  对比图：{path}")

    log.close()


if __name__ == "__main__":
    main()
