# -*- coding: utf-8 -*-
"""
对比：自动模式 vs 手动涂抹模式（模拟用户完美涂抹）

用真实反射区（|I-T|>8 膨胀）代替用户涂抹，测：
  A0 自动模式（v3 + 门控对比度恢复）
  A1 手动涂抹：涂抹区 R̂×(1+1.2)
  A2 手动涂抹：涂抹区 R̂×(1+2.0)（更强）
  A3 手动涂抹 + 区域内独立估计反射（不依赖网络 R̂）
     —— 用"涂抹区内 vs 外围"的亮度差直接估计需要减多少

A3 是检验"网络 R̂ 是否成为瓶颈"的关键：
  若 A3 明显好于 A1/A2，说明网络在涂抹区估不足，应该改用独立估计。
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)
from demo_app_v2 import contrast_restore

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CROP = 4


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "manual_vs_auto.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("自动模式 vs 手动涂抹模式（用真实反射区模拟完美涂抹）")
    P("=" * 80)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, auto_l = [], []
    m12_l, m20_l, m_ind_l = [], [], []
    m0_l, m03_l = [], []
    net_R_mean, true_R_mean = [], []

    with torch.no_grad():
        for k, f in enumerate(vf):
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

            gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # 模拟用户涂抹：真实反射区膨胀
            mask = cv2.dilate((np.abs(gi - gt) > 8).astype(np.uint8),
                              np.ones((15, 15), np.uint8)).astype(np.float32)
            if mask.sum() < 5000:
                continue
            ms = cv2.GaussianBlur(mask, (0, 0), 5)
            mb = mask > 0.5

            # 记录：网络估计 vs 真实需要减的
            true_R = gi - gt                                   # 真实反射（灰阶）
            net_R_mean.append(float(R[mb].mean()))
            true_R_mean.append(float(true_R[mb].mean()))

            # A0 自动模式
            O0 = np.clip(If - R[:, :, None], 0, 255)
            p95 = float(np.percentile(R, 95))
            if p95 > 25:
                O0 = contrast_restore(O0, R, 0.5, 21)

            # A1 / A2 涂抹区放大
            def boost(scale):
                R2 = R * (1.0 + scale * ms)
                O = np.clip(If - R2[:, :, None], 0, 255)
                return contrast_restore(O, R2, 0.5, 21)

            # A3 区域内独立估计：用"涂抹区内亮度 - 外围局部亮度"作为反射估计
            #    外围 = 涂抹区外的局部均值（大尺度模糊后取外层）
            mu_big = cv2.blur(gi, (81, 81))
            R_ind = np.maximum(R, np.maximum(mu_big - gt, 0) * 0)  # 占位，下面重算
            # 正经做法：区内估计 = 区内均值 - 附近区外均值
            outside = (~mb).astype(np.float32)
            if outside.sum() > 1000:
                out_mean = float((gi * outside).sum() / outside.sum())
                in_mean = float(gi[mb].mean())
                gap = max(in_mean - out_mean, 0.0)
                # 按区内"相对亮度的分布"分配这个 gap
                local = gi - cv2.blur(gi, (61, 61))
                wgt = np.clip(local / (np.abs(local[mb]).mean() + 1e-6), 0, 3)
                R_ind = np.where(mb, np.maximum(R, gap * wgt), R)
            else:
                R_ind = R
            O3 = np.clip(If - R_ind[:, :, None], 0, 255)
            O3 = contrast_restore(O3, R_ind, 0.5, 21)

            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(Ic, Tc))
            auto_l.append(psnr(O0[CROP:-CROP, CROP:-CROP], Tc))
            m12_l.append(psnr(boost(1.2)[CROP:-CROP, CROP:-CROP], Tc))
            m20_l.append(psnr(boost(2.0)[CROP:-CROP, CROP:-CROP], Tc))
            m_ind_l.append(psnr(O3[CROP:-CROP, CROP:-CROP], Tc))

            # M0 涂抹区不放大，只强制做对比度恢复
            O_m0 = np.clip(If - R[:, :, None], 0, 255)
            O_m0 = contrast_restore(O_m0, R, 0.5, 21)
            m0_l.append(psnr(O_m0[CROP:-CROP, CROP:-CROP], Tc))

            # M1 涂抹区只放大 0.3 倍（温和）
            O_m1 = np.clip(If - (R * (1.0 + 0.3 * ms))[:, :, None], 0, 255)
            O_m1 = contrast_restore(O_m1, R, 0.5, 21)
            m03_l.append(psnr(O_m1[CROP:-CROP, CROP:-CROP], Tc))

            if (k + 1) % 60 == 0:
                P(f"  已处理 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    strong = base < 24
    P(f"\n样本 {len(base)} 张")
    P(f"\n【网络在反射区的估计 vs 真实需要减的量】")
    P(f"  网络 R̂ 均值   : {np.mean(net_R_mean):.2f} 灰阶")
    P(f"  真实反射均值  : {np.mean(true_R_mean):.2f} 灰阶")
    P(f"  → 网络只估到真实的 {np.mean(net_R_mean) / max(np.mean(true_R_mean), 1e-6) * 100:.1f}%")

    P(f"\n{'=' * 70}")
    P(f"{'方案':34s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s}")
    P("-" * 70)
    for nm, arr in [("输入基线", base),
                    ("A0 自动模式（当前主路线）", np.array(auto_l)),
                    ("M0 涂抹区不放大，只强制对比度恢复", np.array(m0_l)),
                    ("M1 涂抹区 R̂×1.3（温和）", np.array(m03_l)),
                    ("A1 涂抹区 R̂×2.2", np.array(m12_l)),
                    ("A2 涂抹区 R̂×3.0", np.array(m20_l)),
                    ("A3 涂抹区独立估计反射", np.array(m_ind_l))]:
        if nm == "输入基线":
            P(f"{nm:34s} {arr.mean():9.3f} {'—':>9s} {'—':>9s}")
        else:
            d = arr - base
            P(f"{nm:34s} {arr.mean():9.3f} {d.mean():+9.3f} {d[strong].mean():+9.3f}")

    log.close()


if __name__ == "__main__":
    main()