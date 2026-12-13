# -*- coding: utf-8 -*-
"""
诊断：v3 输出的亮度偏差是"加性"还是"乘性"？有没有色偏？

这决定后续该用哪类校正方法：
  加性偏差 O ≈ T + b   → 用常数/局部偏移补偿
  乘性偏差 O ≈ a·T     → 用增益场（Retinex / 曝光校正）
  两者都有 O ≈ a·T + b → 用仿射校正

同时检查三个通道的偏差是否一致（不一致=有色偏，需要色彩恢复）。

结论写入 结果/审计/v3_bias_type.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "v3_bias_type.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("v3 输出亮度偏差的类型诊断")
    P("=" * 80)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    A, B, R2 = [], [], []          # 逐图 O = a*T + b 的拟合
    ch_bias = []                   # 三通道偏差
    resid_add, resid_mul, resid_aff = [], [], []

    with torch.no_grad():
        for f in vf:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
            O = np.clip(If - R[:, :, None], 0, 255)

            gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            m = np.abs(gi - gt) > 8
            if m.sum() < 3000:
                continue

            og = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            x, y = gt[m], og[m]

            # 仿射拟合 O = a*T + b
            xm, ym = x.mean(), y.mean()
            xv = ((x - xm) ** 2).mean()
            if xv < 1e-6:
                continue
            a = float(((x - xm) * (y - ym)).mean() / xv)
            b = float(ym - a * xm)
            pred = a * x + b
            ss_tot = float(((y - ym) ** 2).sum()) + 1e-9
            r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss_tot

            A.append(a)
            B.append(b)
            R2.append(r2)

            # 三种模型的残差（越小越好）
            resid_add.append(float(np.abs(y - (x + (ym - xm))).mean()))       # 只补常数
            resid_mul.append(float(np.abs(y - x * (ym / max(xm, 1e-6))).mean()))  # 只调增益
            resid_aff.append(float(np.abs(y - pred).mean()))

            # 三通道偏差（在反射区）
            for c in range(3):
                ch_bias.append(float(O[:, :, c][m].astype(np.float32).mean()
                                     - T[:, :, c][m].astype(np.float32).mean()))

    A, B, R2 = np.array(A), np.array(B), np.array(R2)
    P(f"\n有效样本 {len(A)} 张（含明显反射）")
    P(f"\n【仿射拟合 O = a·T + b（反射区内）】")
    P(f"  a : 均值 {A.mean():.4f}  中位 {np.median(A):.4f}  标准差 {A.std():.4f}")
    P(f"  b : 均值 {B.mean():+.2f}   中位 {np.median(B):+.2f}")
    P(f"  R²: 均值 {R2.mean():.4f}（接近1说明 O 和 T 几乎是线性关系）")
    P(f"\n  a>1 的图 {int((A > 1.02).sum())} 张（输出对比度偏高）")
    P(f"  a<1 的图 {int((A < 0.98).sum())} 张（输出对比度偏低）")
    P(f"  |a-1|<0.02 的图 {int((np.abs(A - 1) <= 0.02).sum())} 张（几乎只有加性偏差）")

    P(f"\n【三种校正模型的理论残差（越小越贴合）】")
    P(f"  只补常数(加性): {np.mean(resid_add):.2f} 灰阶")
    P(f"  只调增益(乘性): {np.mean(resid_mul):.2f} 灰阶")
    P(f"  仿射(两者都调): {np.mean(resid_aff):.2f} 灰阶")

    P(f"\n【三通道偏差（反射区内 O-T）】")
    cb = np.array(ch_bias).reshape(-1, 3)
    for c, nm in enumerate(["B", "G", "R"]):
        P(f"  {nm} 通道: 均值 {cb[:, c].mean():+.2f} 灰阶")
    P(f"  通道间最大差异: {np.abs(cb.mean(axis=0) - cb.mean(axis=0).mean()).max():.2f} 灰阶")
    P("  （<1 灰阶说明基本无色偏，不需要做色彩恒常性校正）")

    P("\n判读：")
    P("  R² 高 + a≈1 + b≠0  → 加性偏差，用偏移补偿即可")
    P("  R² 高 + a≠1        → 乘性偏差，需要增益场（Retinex/曝光校正）")
    P("  通道差异大          → 需要色彩恢复")

    log.close()


if __name__ == "__main__":
    main()