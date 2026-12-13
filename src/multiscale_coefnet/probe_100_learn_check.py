# -*- coding: utf-8 -*-
"""
探针 100：网络到底学会了"判断反射区域"和"去除反射"吗？

对 val 抽 60 张（覆盖强/中/弱），用 v5b 推理，检查四个量：
  1. 块级相关：|R̂| 与真值 |I−T| 在 32×32 块上的相关（有没有定位能力）
  2. Lift@20%：按 |R̂| 取最大的 20% 像素，其中反射像素的比例 / 全图反射比例
     （=1 说明等于瞎猜，>2 说明有明显定位）
  3. 幅度比：反射区 mean(|R̂|) / mean(|I−T|)
  4. 梯度比：|∇R̂| / |∇(I−T)|（锐利结构保留了多少）

输出 结果/审计/learn_check.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, imread_cn, multiscale_basis, VIN, VGT
from coefnet_v5_train import CorrNet

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
N = 60


def main():
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()
    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                    map_location=DEV, weights_only=True))
    corr.eval()

    log = open(os.path.join(OUT, "learn_check.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 70)
    P("探针 100：v5b 的定位能力与去除幅度（val 抽 60 张）")
    P("=" * 70)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    # 抽 60 张：按输入 PSNR 排序后均匀取，覆盖强/中/弱
    rows = []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        Ic = I[4:-4, 4:-4].astype(np.float64)
        Tc = T[4:-4, 4:-4].astype(np.float64)
        mse = float(((Ic - Tc) ** 2).mean())
        rows.append((99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse), f))
    rows.sort()
    pick = [f for _, f in rows[::max(1, len(rows) // N)][:N]]

    corrs, lifts, amps, grads = [], [], [], []
    for i, f in enumerate(pick):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        h, w = I.shape[:2]
        I32 = I.astype(np.float32)
        grey = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(grey)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            a = net3(X)
            au = torch.nn.functional.interpolate(a, size=(h, w), mode="bilinear",
                                                 align_corners=False)
            d = corr(X)
            du = torch.nn.functional.interpolate(d, size=(h, w), mode="bilinear",
                                                 align_corners=False)
            du = du.view(1, 3, 4, h, w)
            R = ((au[:, None] + du) * Bs[:, None]).sum(2)[0].mean(0).cpu().numpy()

        Dg = (I32 - T.astype(np.float32)).mean(2)
        aR, aD = np.abs(R), np.abs(Dg)

        # 1. 块级相关（32×32 块均值）
        g = 32
        br = cv2.resize(aR, (g, g), interpolation=cv2.INTER_AREA).ravel()
        bd = cv2.resize(aD, (g, g), interpolation=cv2.INTER_AREA).ravel()
        if br.std() > 1e-6 and bd.std() > 1e-6:
            corrs.append(float(np.corrcoef(br, bd)[0, 1]))

        # 2. Lift@20%
        thr = np.percentile(aR, 80)
        sel = aR >= thr
        refl = aD > 15
        if refl.mean() > 0.002:
            lifts.append(float(refl[sel].mean() / refl.mean()))

        # 3/4. 幅度与梯度（只在反射区）
        mask = aD > 15
        if mask.sum() > 1000:
            amps.append(float(aR[mask].mean() / max(aD[mask].mean(), 1e-6)))

        def gm(x):
            gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
            return float(np.sqrt(gx * gx + gy * gy).mean())

        gt, gp = gm(Dg), gm(R)
        if gt > 1e-6:
            grads.append(gp / gt)
        if (i + 1) % 20 == 0:
            P(f"  {i + 1}/{len(pick)} …")

    P(f"\n有效样本 {len(amps)} 张")
    P(f"1. 块级相关  |R̂| vs |I−T| : 中位 {np.median(corrs):.3f}  "
      f"p10 {np.percentile(corrs, 10):.3f}  p90 {np.percentile(corrs, 90):.3f}")
    P(f"2. 定位 Lift@20%          : 中位 {np.median(lifts):.2f}×  "
      f"p10 {np.percentile(lifts, 10):.2f}  p90 {np.percentile(lifts, 90):.2f}（1=瞎猜）")
    P(f"3. 反射区幅度比 R̂/残差     : 中位 {np.median(amps):.1%}")
    P(f"4. 梯度比 |∇R̂|/|∇(I−T)|   : 中位 {np.median(grads):.1%}")
    P("\n判读：1/2 看\"会不会找反射区\"，3/4 看\"去得够不够、结构像不像\"")
    log.close()


if __name__ == "__main__":
    main()
