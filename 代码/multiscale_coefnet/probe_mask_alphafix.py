# -*- coding: utf-8 -*-
"""
探针：如果不做复杂的强度回归，只用"保守固定强度 + 粗略 mask"，能不能稳过基线？

上一轮 probe_mask_sensitivity 显示：最优 α 平均只有 0.12（大多数图根本不该动），
而固定 α=0.5 会毁掉 268/300 张。所以真正的命门是"强度给多大"，不是"mask 准不准"。
这里直接扫固定 α，配合两种质量的 mask，找出一个能稳定正收益的安全档位。

结果写入 结果/审计/mask_alphafix.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def veil_estimate(I, k=15, pct=5.0):
    D = cv2.erode(I.min(axis=2), np.ones((k, k), np.uint8)).astype(np.float32)
    return np.maximum(D - np.percentile(D, pct), 0.0)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "mask_alphafix.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("固定强度 × 两种 mask 的增益（不做强度回归，只用保守固定值）")
    P("=" * 84)

    base_all, strong_flag = [], []
    # gains[mask][alpha] = 每张的 dB 增益
    masks = ["L0 完美", "L1 膨胀+糊边"]
    gains = {m: {a: [] for a in ALPHAS} for m in masks}

    for k, f in enumerate(files):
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
        M = cv2.dilate((diff > 8).astype(np.uint8), np.ones((9, 9), np.uint8))
        if M.mean() < 0.01:
            idx = np.unravel_index(np.argmax(diff), diff.shape)
            M = cv2.circle(M, (idx[1], idx[0]), 40, 1, -1)

        W0 = M.astype(np.float32)
        W1 = np.clip(cv2.dilate(cv2.GaussianBlur(W0, (0, 0), 8.0), np.ones((11, 11), np.uint8)), 0, 1)

        for name, W in (("L0 完美", W0), ("L1 膨胀+糊边", W1)):
            Wm = W[:, :, None]
            WV = Wm * V[:, :, None]
            for a in ALPHAS:
                O = np.clip(I - a * WV, 0, 255)
                p = psnr(float(((O - T) ** 2).sum()), n_px)
                gains[name][a].append(p - p_base)

        base_all.append(p_base)
        strong_flag.append(p_base < 24)
        if (k + 1) % 100 == 0:
            P(f"  已处理 {k + 1}/{len(files)} …")

    base_all = np.array(base_all)
    strong_flag = np.array(strong_flag)

    P(f"\n样本 {len(base_all)} 张，输入基线 {base_all.mean():.2f} dB，"
      f"强档（<24dB）{int(strong_flag.sum())} 张")

    for name in masks:
        P(f"\n【{name}】")
        P(f"{'α':>6s} {'全量增益':>10s} {'强档':>9s} {'弱档':>9s} {'提升张数':>8s} {'变差张数':>8s}")
        P("-" * 58)
        for a in ALPHAS:
            g = np.array(gains[name][a])
            P(f"{a:6.2f} {g.mean():+10.3f} {g[strong_flag].mean():+9.3f} {g[~strong_flag].mean():+9.3f} "
              f"{int((g > 0.1).sum()):8d} {int((g < -0.1).sum()):8d}")

    log.close()


if __name__ == "__main__":
    main()