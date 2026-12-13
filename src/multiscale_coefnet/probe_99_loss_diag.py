# -*- coding: utf-8 -*-
"""
探针 99：训练目标/数据是不是让网络"学错方向"？

用户质疑：这块反射去不掉，会不会是指标/训练目标的问题？
检查三件事：
  1. 训练集里反射强度的分布——强反射样本到底占多少？
  2. 训练时的随机 512 裁剪，有多少几乎不含反射？（网络被"无反射样本"淹没）
  3. v5b 输出的反射层 R 与 oracle R 的梯度幅度对比
     （TV 正则 0.005 作用在 R 上，可能把本该锐利的反射边界抹平了）

输出 结果/审计/loss_diag.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, TIN, TGT, VIN, VGT, DEV, multiscale_basis

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
S = 512


def main():
    log = open(os.path.join(OUT, "loss_diag.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 72)
    P("探针 99：训练目标/数据里可能让网络学偏的地方")
    P("=" * 72)

    # ---------- 1 & 2：反射分布与随机裁剪 ----------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))[:300]
    frac_img, frac_crop, crop_stats = [], [], []
    rng = np.random.RandomState(0)
    for f in tf:
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        Dm = np.abs(I.astype(np.float32) - T.astype(np.float32)).mean(2)
        frac_img.append(float((Dm > 15).mean()))
        h, w = Dm.shape
        if h < S or w < S:
            continue
        y = rng.randint(0, h - S + 1)
        x = rng.randint(0, w - S + 1)
        c = Dm[y:y + S, x:x + S]
        frac_crop.append(float((c > 15).mean()))
        crop_stats.append(float(c.mean()))

    fi = np.array(frac_img)
    fc = np.array(frac_crop)
    P("\n【1】整图反射面积（|I−T|>15 的像素占比，300 张训练图）")
    P(f"  中位数 {np.median(fi):.1%}   p10 {np.percentile(fi, 10):.1%}   p90 {np.percentile(fi, 90):.1%}")
    P(f"  几乎无反射（<5%）的图：{float((fi < 0.05).mean()):.0%}")

    P("\n【2】随机 512 裁剪里的反射面积（模拟当前训练采样）")
    P(f"  中位数 {np.median(fc):.1%}   p10 {np.percentile(fc, 10):.1%}   p90 {np.percentile(fc, 90):.1%}")
    P(f"  **几乎无反射（<5%）的裁剪：{float((fc < 0.05).mean()):.0%}**")
    P(f"  反射面积 >30% 的裁剪：{float((fc > 0.3).mean()):.1%}")
    P("  → 若\"无反射裁剪\"占比很高，网络大部分时间在学\"不要动\"，强反射区样本严重不足")

    # ---------- 3：R 的梯度幅度 ----------
    P("\n【3】v5b 的反射层 R 与 oracle R 的梯度幅度（val_0024 反射最强窗口）")
    from coefnet_v3_train import CoefResNet
    from coefnet_v5_train import CorrNet
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()
    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                    map_location=DEV, weights_only=True))
    corr.eval()

    f = "val_0024.jpg"
    I = imread_cn(os.path.join(VIN, f))
    T = imread_cn(os.path.join(VGT, f))
    I32 = I.astype(np.float32)
    T32 = T.astype(np.float32)
    h, w = I32.shape[:2]
    Dm = np.abs(I32 - T32).mean(2)
    best, pos = -1, (0, 0)
    for y in range(0, h - S + 1, 64):
        for x in range(0, w - S + 1, 64):
            v = float(Dm[y:y + S, x:x + S].mean())
            if v > best:
                best, pos = v, (y, x)
    y0, x0 = pos
    sl = (slice(y0, y0 + S), slice(x0, x0 + S))

    gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        a = net3(X)
        au = torch.nn.functional.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
        d = corr(X)
        du = torch.nn.functional.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        du = du.view(1, 3, 4, h, w)
        R5 = ((au[:, None] + du) * Bs[:, None]).sum(2)[0].mean(0).cpu().numpy()

    D = I32 - T32
    Dg = D.mean(2)

    def gradmag(x):
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.sqrt(gx * gx + gy * gy).mean())

    g_true = gradmag(Dg[sl])
    g_pred = gradmag(R5[sl])
    P(f"  真值残差 |∇(I−T)| 均值 : {g_true:.3f}")
    P(f"  v5b 反射层 |∇R̂| 均值   : {g_pred:.3f}   （比值 {g_pred / max(g_true, 1e-6):.2f}）")
    P("  → 比值明显 <1 说明网络输出的 R 被抹平（TV 正则 + L1 中位数效应）")

    log.close()


if __name__ == "__main__":
    main()
