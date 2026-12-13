# -*- coding: utf-8 -*-
"""v5c（s=0.7）的 SSIM 评测：分层抽 150 张，输入 / v5b / v5c"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, VIN, VGT, DEV
from coefnet_v5_train import psnr_ab
from coefnet_v5c_train import CoefNetV5C, multiscale6

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CROP = 4
N = 150


def ssim_of(a, b):
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def main():
    net = CoefNetV5C().to(DEV)
    net.thin.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5c_thin.pth"),
                                        map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "ssim_v5c.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    tmp = []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        tmp.append((psnr_ab(I[4:-4, 4:-4].astype(np.float64),
                            T[4:-4, 4:-4].astype(np.float64)), f))
    tmp.sort()
    pick = [f for _, f in tmp[::max(1, len(tmp) // N)][:N]]

    rows = []
    for k, f in enumerate(pick):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        I32 = I.astype(np.float32)
        h, w = I.shape[:2]
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        b6 = torch.from_numpy(multiscale6(gray)[None]).float().to(DEV)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        with torch.no_grad():
            Rb = net.base(X, b6[:, 2:].contiguous())
            d = net.thin(X)
            du = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False).view(1, 3, 2, h, w)
            Rt = (du * b6[:, None, :2]).sum(2)
        Ob = np.clip(I32 - Rb[0].permute(1, 2, 0).cpu().numpy(), 0, 255).astype(np.uint8)
        Oc = np.clip(I32 - (Rb + 0.7 * Rt)[0].permute(1, 2, 0).cpu().numpy(), 0, 255).astype(np.uint8)
        sl = (slice(CROP, -CROP), slice(CROP, -CROP))
        rows.append((ssim_of(I[sl], T[sl]), ssim_of(Ob[sl], T[sl]), ssim_of(Oc[sl], T[sl]),
                     psnr_ab(I32[sl], T.astype(np.float32)[sl])))
        if (k + 1) % 30 == 0:
            P(f"  {k + 1}/{len(pick)} …")

    arr = np.array(rows)
    hard = arr[:, 3] < 24
    P(f"\n全部 {len(rows)} 张：输入 {arr[:,0].mean():.4f} / v5b {arr[:,1].mean():.4f} / v5c {arr[:,2].mean():.4f}")
    P(f"强反射 {int(hard.sum())} 张：输入 {arr[hard,0].mean():.4f} / v5b {arr[hard,1].mean():.4f} / v5c {arr[hard,2].mean():.4f}")
    log.close()


if __name__ == "__main__":
    main()
