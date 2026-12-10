# -*- coding: utf-8 -*-
"""
探针：只做"整体亮度/增益调整"能拿到多少？（不看反射形状，只对齐全局统计）

动机：why_no_touch 发现 V̂ 与真实反射强度负相关（-0.579），"按 V̂ 减"方向就是错的。
那就退一步，只用最粗的全局量，看还有没有正向空间。

  S1 常数减：O = I - c        （最优 c 有闭式解 = mean(I-T)）
  S2 全图增益：O = I * g      （最优 g = <I,T>/<I,I>）
  S3 仿射：O = a*I + b        （等价于"先减后乘"，最小二乘闭式解）

这里算的都是逐图 oracle（用 GT 求最优参数），代表"这条路的上界"。
参数用闭式解，不扫网格，所以很快。

结果写入 结果/审计/global_shift.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "global_shift.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("只调全局亮度/增益（逐图 oracle，闭式解）")
    P("=" * 80)

    base, s1, s2, s3 = [], [], [], []
    c_list, g_list = [], []

    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP].astype(np.float32)
        T = T[CROP:-CROP, CROP:-CROP].astype(np.float32)
        n_px = I.shape[0] * I.shape[1] * 3
        p0 = psnr(float(((I - T) ** 2).sum()), n_px)

        # S1 常数减：c* = mean(I - T)
        c = float((I - T).mean())
        O1 = np.clip(I - c, 0, 255)
        p1 = psnr(float(((O1 - T) ** 2).sum()), n_px)

        # S2 全图增益：g* = <I,T>/<I,I>
        g = float((I * T).sum() / max((I * I).sum(), 1e-9))
        O2 = np.clip(I * g, 0, 255)
        p2 = psnr(float(((O2 - T) ** 2).sum()), n_px)

        # S3 仿射：T ≈ a*I + b，最小二乘闭式解
        xm, ym = float(I.mean()), float(T.mean())
        xv = float(((I - xm) ** 2).mean())
        cov = float(((I - xm) * (T - ym)).mean())
        a = cov / xv if xv > 1e-9 else 1.0
        b = ym - a * xm
        O3 = np.clip(a * I + b, 0, 255)
        p3 = psnr(float(((O3 - T) ** 2).sum()), n_px)

        base.append(p0)
        s1.append(p1 - p0)
        s2.append(p2 - p0)
        s3.append(p3 - p0)
        c_list.append(c)
        g_list.append(g)

    base = np.array(base)
    s1, s2, s3 = np.array(s1), np.array(s2), np.array(s3)
    c_list, g_list = np.array(c_list), np.array(g_list)
    strong = base < 24

    P(f"\n样本 {len(base)} 张，输入基线 {base.mean():.2f} dB，强档 {int(strong.sum())} 张")
    P(f"\n{'方案':22s} {'全量':>9s} {'强档':>9s} {'弱档':>9s} {'提升张数':>8s} {'变差张数':>8s}")
    P("-" * 72)
    for name, g in [("S1 常数减 (oracle)", s1), ("S2 全图增益 (oracle)", s2), ("S3 仿射 (oracle)", s3)]:
        P(f"{name:22s} {g.mean():+9.3f} {g[strong].mean():+9.3f} {g[~strong].mean():+9.3f} "
          f"{int((g > 0.1).sum()):8d} {int((g < -0.1).sum()):8d}")

    P(f"\n最优常数 c 的分布：均值 {c_list.mean():.2f}，中位 {np.median(c_list):.2f}，"
      f"范围 [{c_list.min():.1f}, {c_list.max():.1f}]")
    P(f"最优增益 g 的分布：均值 {g_list.mean():.3f}，中位 {np.median(g_list):.3f}，"
      f"范围 [{g_list.min():.2f}, {g_list.max():.2f}]")
    P("（c>0 表示 GT 比输入暗，g<1 表示 GT 整体更暗）")

    log.close()


if __name__ == "__main__":
    main()