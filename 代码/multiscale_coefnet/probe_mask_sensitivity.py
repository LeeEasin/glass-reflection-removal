# -*- coding: utf-8 -*-
"""
探针：反射区域 mask 估得不准时，传统减法还剩多少收益？

上一轮 probe_method_ceiling.py 证明：mask 完美 + 强度最优 = 全量 +1.03dB。
但真实的 mask 预测器不可能完美。这里人为把完美 mask 逐步劣化，
测"mask 精度 → 最终增益"的关系，回答"改完之后到底能不能比基线好"。

劣化方式（模拟真实检测器的典型错误）：
  L0 完美 mask
  L1 边界糊（高斯 sigma=8）+ 膨胀 5 像素 —— 定位偏大
  L2 随机丢掉 30% 的反射像素 + 随机误检 10% 的背景 —— 中等检测器
  L3 随机丢掉 60% 的反射像素 + 随机误检 30% 的背景 —— 差检测器

每种 mask 下报两个策略：
  P1 固定强度 α=0.5（保守、现实可用的策略）
  P2 逐图搜最优强度（上界）

结果写入 结果/审计/mask_sensitivity.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
ALPHAS = np.arange(0.0, 1.25, 0.05)
RNG = np.random.RandomState(2026)


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def veil_estimate(I, k=15, pct=5.0):
    D = cv2.erode(I.min(axis=2), np.ones((k, k), np.uint8)).astype(np.float32)
    return np.maximum(D - np.percentile(D, pct), 0.0)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def best_alpha_sse(I, T, Wm, V3):
    """
    不求 26 次循环，直接解析求最优 α。
    SSE(α) = Σ[(I-T) - α·W·V]² = a0 - 2α·a1 + α²·a2，
    W·V 对三通道相同，所以可以把通道求和提到前面。
    """
    D = I - T
    WV = Wm * V3                       # 与通道无关，形状 (H,W,1)
    a0 = float((D * D).sum())
    a1 = 3.0 * float((WV * D.mean(axis=2, keepdims=True)).sum())
    a2 = 3.0 * float((WV * WV).sum())
    if a2 < 1e-9:
        return 0.0, a0
    al = float(np.clip(a1 / a2, 0.0, 1.2))
    # 带 clip 的实际 SSE（截断到 [0,255] 后重算一次）
    O = np.clip(I - al * WV, 0, 255)
    return al, float(((O - T) ** 2).sum())


def degrade(m, level):
    """把完美 mask 按等级劣化，返回 float 权重图 0~1"""
    w = m.astype(np.float32)
    if level == 0:
        return w
    if level == 1:
        w = cv2.GaussianBlur(w, (0, 0), 8.0)
        w = cv2.dilate(w, np.ones((11, 11), np.uint8))
        return np.clip(w, 0, 1)
    if level == 2:
        keep = RNG.rand(*m.shape) > 0.30          # 丢掉 30% 反射像素
        drop = RNG.rand(*m.shape) < 0.10          # 误检 10% 背景
        return np.where(m, keep, drop).astype(np.float32)
    if level == 3:
        keep = RNG.rand(*m.shape) > 0.60
        drop = RNG.rand(*m.shape) < 0.30
        return np.where(m, keep, drop).astype(np.float32)
    raise ValueError(level)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "mask_sensitivity.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("mask 精度敏感性：检测器做不到完美时，传统减法还剩多少收益")
    P(f"样本 val_300 全量 {len(files)} 张，PSNR 四周裁 {CROP} 像素")
    P("=" * 82)

    levels = [0, 1, 2, 3]
    res = {L: {"iou": [], "p1": [], "p2": [], "al": [], "base": []} for L in levels}
    done = 0

    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP].astype(np.float32)
        T = T[CROP:-CROP, CROP:-CROP].astype(np.float32)
        n_px = I.shape[0] * I.shape[1] * 3
        p_base = psnr(float(((I - T) ** 2).sum()), n_px)

        V = veil_estimate(I.astype(np.uint8))
        diff = np.abs(I - T).mean(axis=2)
        M = (diff > 8).astype(np.uint8)
        M = cv2.dilate(M, np.ones((9, 9), np.uint8))
        if M.mean() < 0.01:
            idx = np.unravel_index(np.argmax(diff), diff.shape)
            M = cv2.circle(M, (idx[1], idx[0]), 40, 1, -1)

        for L in levels:
            W = degrade(M, L)
            # 与完美 mask 的 IoU
            a = W > 0.5
            b = M.astype(bool)
            inter = np.logical_and(a, b).sum()
            uni = np.logical_or(a, b).sum()
            iou = float(inter) / max(1, uni)

            Wm = W[:, :, None]
            O = np.clip(I - 0.5 * Wm * V[:, :, None], 0, 255)
            p1 = psnr(float(((O - T) ** 2).sum()), n_px)

            best_al, best_sse = best_alpha_sse(I, T, Wm, V[:, :, None])
            best_p = psnr(best_sse, n_px)

            res[L]["iou"].append(iou)
            res[L]["p1"].append(p1 - p_base)
            res[L]["p2"].append(best_p - p_base)
            res[L]["al"].append(best_al)
            res[L]["base"].append(p_base)
        done += 1
        if done % 50 == 0:
            P(f"  已处理 {done}/{len(files)} …")

    names = {0: "L0 完美 mask", 1: "L1 边界糊+膨胀", 2: "L2 中等检测器", 3: "L3 差检测器"}
    P(f"\n{'版本':18s} {'IoU':>7s} {'α=0.5 增益':>12s} {'最优α增益':>11s} {'平均α*':>7s} {'变差张数':>8s}")
    P("-" * 74)
    for L in levels:
        iou = np.mean(res[L]["iou"])
        p1 = np.array(res[L]["p1"])
        p2 = np.array(res[L]["p2"])
        al = np.mean(res[L]["al"])
        nbad = int((p1 < -0.05).sum())
        P(f"{names[L]:18s} {iou:7.3f} {p1.mean():+12.3f} {p2.mean():+11.3f} {al:7.2f} {nbad:8d}")

    base = np.mean(res[0]["base"])
    P(f"\n输入基线 PSNR = {base:.2f} dB")

    # 分强弱：看强图能不能撑住
    strong = np.array(res[0]["base"]) < 24
    P(f"\n按输入质量分档（基线<24dB 视为强反射，{int(strong.sum())} 张），固定 α=0.5：")
    for L in levels:
        p1 = np.array(res[L]["p1"])
        P(f"  {names[L]:18s} 强档 {p1[strong].mean():+.3f} dB   弱档 {p1[~strong].mean():+.3f} dB")

    # 把"固定α"下的分布也列一下，看多少张真能提升
    P("\n固定 α=0.5 时各版本的提升张数（>+0.1dB 算提升）：")
    for L in levels:
        p1 = np.array(res[L]["p1"])
        P(f"  {names[L]:18s} 提升 {int((p1 > 0.1).sum()):3d} 张 / 基本不变 "
          f"{int(((p1 >= -0.1) & (p1 <= 0.1)).sum()):3d} 张 / 变差 {int((p1 < -0.1).sum()):3d} 张")

    log.close()


if __name__ == "__main__":
    main()