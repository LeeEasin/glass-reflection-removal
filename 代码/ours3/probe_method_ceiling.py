# -*- coding: utf-8 -*-
"""
探针：传统方法在这份数据上的"天花板"到底有多高。

思路：把传统方法最吃亏的两件事都人为补上，看能补到多少。
  A  全图暗通道减法，固定强度（我们路线4 的真实水平）
  B  只给"完美反射区域定位"（mask 由 GT 反推），强度仍固定
  C  完美定位 + 逐图搜最优强度（oracle 剂量）
  D  C 之上再加一步全局亮度/增益拟合（模拟最好的"像素复原")

如果 C、D 仍然接近 0dB，说明瓶颈不在定位/调参，而在"减法"这个变换族本身
逼近不了这份数据的 GT（后者是 OPPO AI + Photoshop 修出来的）。

结果写入 结果/审计/method_ceiling.txt
"""
import os
import sys
import numpy as np
import cv2

def veil_estimate(I, k=15, pct=5.0):
    # 与 路线4 route4_dcp.veil_estimate 完全相同的公式（那边依赖 tools，这里内联）
    D = cv2.erode(I.min(axis=2), np.ones((k, k), np.uint8)).astype(np.float32)
    return np.maximum(D - np.percentile(D, pct), 0.0)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4          # 官方评测协议：四周裁 4 像素
ALPHAS = np.arange(0.0, 1.25, 0.05)


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr_from_sse(sse, n):
    if sse <= 1e-9:
        return 99.0
    return 10.0 * np.log10(255.0 * 255.0 * n / sse)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "method_ceiling.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("传统方法天花板实验：把定位和调参都换成 oracle，看还剩多少空间")
    P(f"样本：val_300 全量 {len(files)} 张，PSNR 按官方协议四周裁 {CROP} 像素、全通道")
    P("=" * 80)

    acc = {k: [] for k in ["base", "a_full", "b_mask", "c_oracle", "d_gain", "mask_ratio"]}
    done = 0

    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP].astype(np.float32)
        T = T[CROP:-CROP, CROP:-CROP].astype(np.float32)
        h, w = I.shape[:2]
        n_px = h * w * 3

        # ---------- 基线 ----------
        sse_base = float(((I - T) ** 2).sum())
        p_base = psnr_from_sse(sse_base, n_px)

        # ---------- 面纱估计（路线4） ----------
        V = veil_estimate(I.astype(np.uint8), k=15, pct=5.0)
        V3 = V[:, :, None]

        # A：全图减法，固定 α=0.4
        oa = np.clip(I - 0.4 * V3, 0, 255)
        p_a = psnr_from_sse(float(((oa - T) ** 2).sum()), n_px)

        # ---------- 完美定位：mask 由 GT 反推 ----------
        diff = np.abs(I - T).mean(axis=2)
        M = (diff > 8).astype(np.uint8)
        M = cv2.dilate(M, np.ones((9, 9), np.uint8))
        m = M.astype(bool)
        # 至少保住 1% 面积，避免全零
        if m.mean() < 0.01:
            idx = np.unravel_index(np.argmax(diff), diff.shape)
            M = cv2.circle(M, (idx[1], idx[0]), 40, 1, -1)
            m = M.astype(bool)

        # B：完美定位 + 固定 α=0.4
        ob = I.copy()
        ob[m] = np.clip(I[m] - 0.4 * V[m][:, None], 0, 255)
        p_b = psnr_from_sse(float(((ob - T) ** 2).sum()), n_px)

        # C：完美定位 + oracle 强度（只替换 mask 内像素，SSE 可分块算）
        sse_out = float(((I[~m] - T[~m]) ** 2).sum())
        Im, Vm, Tm = I[m], V[m][:, None], T[m]
        best_p, best_al = -1.0, 0.0
        best_O_m = None
        for al in ALPHAS:
            Om = np.clip(Im - al * Vm, 0, 255)
            sse = sse_out + float(((Om - Tm) ** 2).sum())
            p = psnr_from_sse(sse, n_px)
            if p > best_p:
                best_p, best_al, best_O_m = p, float(al), Om

        # D：在 C 结果上再做全局线性拟合 T ≈ a*O + b（模拟最好的"像素复原"）
        O_c = I.copy()
        O_c[m] = best_O_m
        Oc = O_c.reshape(-1, 3)
        Tc = T.reshape(-1, 3)
        a_, b_ = np.polyfit(Oc.mean(axis=1), Tc.mean(axis=1), 1)
        O_d = np.clip(O_c * a_ + b_, 0, 255)
        p_d = psnr_from_sse(float(((O_d - T) ** 2).sum()), n_px)

        acc["base"].append(p_base)
        acc["a_full"].append(p_a - p_base)
        acc["b_mask"].append(p_b - p_base)
        acc["c_oracle"].append(best_p - p_base)
        acc["d_gain"].append(p_d - p_base)
        acc["mask_ratio"].append(float(m.mean()))

        done += 1
        if done % 50 == 0:
            P(f"  已处理 {done} 张 …")

    base = np.array(acc["base"])
    P(f"\n样本数 = {done}")
    P(f"\n输入基线 PSNR            = {base.mean():.2f} dB")
    P("\n相对基线的增益（dB）:")
    P(f"  A 全图减法 α=0.4         = {np.mean(acc['a_full']):+.3f} ± {np.std(acc['a_full']):.3f}")
    P(f"  B 完美定位 α=0.4         = {np.mean(acc['b_mask']):+.3f} ± {np.std(acc['b_mask']):.3f}")
    P(f"  C 完美定位 + oracle 强度 = {np.mean(acc['c_oracle']):+.3f} ± {np.std(acc['c_oracle']):.3f}")
    P(f"  D C + 全局亮度拟合       = {np.mean(acc['d_gain']):+.3f} ± {np.std(acc['d_gain']):.3f}")
    P(f"\n完美 mask 平均覆盖率     = {np.mean(acc['mask_ratio']) * 100:.1f}%")

    c = np.array(acc["c_oracle"])
    P("\nC 的分布：")
    P(f"  提升的图   {int((c > 0.05).sum())} 张")
    P(f"  基本不变   {int((np.abs(c) <= 0.05).sum())} 张")
    P(f"  变差的图   {int((c < -0.05).sum())} 张")
    P(f"  C 的最大值 = {c.max():+.2f} dB，最小值 = {c.min():+.2f} dB")

    # 分强弱看
    strong = base < 24
    if strong.sum() > 0:
        P(f"\n按输入质量分档（基线 <24dB 视为强反射，{int(strong.sum())} 张）:")
        P(f"  强档 A = {np.mean(np.array(acc['a_full'])[strong]):+.3f}   "
          f"B = {np.mean(np.array(acc['b_mask'])[strong]):+.3f}   "
          f"C = {np.mean(c[strong]):+.3f}   D = {np.mean(np.array(acc['d_gain'])[strong]):+.3f}")
        P(f"  弱档 A = {np.mean(np.array(acc['a_full'])[~strong]):+.3f}   "
          f"B = {np.mean(np.array(acc['b_mask'])[~strong]):+.3f}   "
          f"C = {np.mean(c[~strong]):+.3f}   D = {np.mean(np.array(acc['d_gain'])[~strong]):+.3f}")

    log.close()


if __name__ == "__main__":
    main()