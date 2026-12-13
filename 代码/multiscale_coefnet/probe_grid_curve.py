# -*- coding: utf-8 -*-
"""
探针 89b：增益网格分辨率曲线（8 / 16 / 32）+ g 下限对照

探针 89 只测了 8×8 网格（32.252）。GainNet 输出 1/64 网格，
对 512 裁剪是 8×8，对全图推理是 16×16 —— 需要知道更细网格的上界涨多少，
决定要不要把网络输出做细（head 后上采样+精化）。

顺带测 g_lo=1.0（只恢复不压低）与 g_lo=0.5 的差距——网络版 g≥1。

用 val 缓存（uint8 的 v3 输出）跑，快。
结论写入 结果/审计/grid_curve.txt
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_contrast_restore import local_stats

CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
VGT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def grid_gain_oracle(O, GT, k=21, grid=8, g_lo=0.5, g_hi=2.5):
    """8/16/32 网格增益：每块最小二乘解 g，双线性放大回全图"""
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, sd = local_stats(og, k)
    D = O.astype(np.float32) - mu[:, :, None]
    G = GT.astype(np.float32) - mu[:, :, None]
    h, w = og.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    gmap = np.ones((grid, grid), np.float32)
    for i in range(grid):
        for j in range(grid):
            Dp = D[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            Gp = G[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            num = float((Dp * Gp).sum())
            den = float((Dp * Dp).sum())
            gmap[i, j] = num / max(den, 1e-6)
    gmap = np.clip(gmap, g_lo, g_hi)
    gfull = cv2.resize(gmap, (w, h), interpolation=cv2.INTER_LINEAR)
    out = mu[:, :, None] + D * gfull[:, :, None]
    return np.clip(out, 0, 255)


def main():
    log = open(os.path.join(OUT, "grid_curve.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("探针 89b：增益网格分辨率曲线（val 缓存，oracle 上界）")
    P("=" * 78)

    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))

    rows = {k: [] for k in ["base", "v3c", "g8", "g16", "g32", "g8_lo1"]}
    for i, f in enumerate(vf):
        I = imread_cn(os.path.join(CACHE, "val_input", f))
        O = imread_cn(os.path.join(CACHE, "val_out", f)).astype(np.float32)
        T = imread_cn(os.path.join(VGT, f))
        if I is None or O is None or T is None or I.shape != T.shape:
            continue
        Tf = T.astype(np.float32)
        Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        rows["base"].append(psnr(Ic, Tc))
        rows["v3c"].append(psnr(O[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        for grid, key in [(8, "g8"), (16, "g16"), (32, "g32")]:
            Og = grid_gain_oracle(O, Tf, grid=grid)
            rows[key].append(psnr(Og[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        # g 下限 1.0（只恢复不压低）—— 网络版参数化的限制
        Og = grid_gain_oracle(O, Tf, grid=8, g_lo=1.0)
        rows["g8_lo1"].append(psnr(Og[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        if (i + 1) % 100 == 0:
            P(f"  {i + 1}/{len(vf)} …")

    base = np.array(rows["base"])
    strong = base < 24
    P(f"\n{'方案':28s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s}")
    P("-" * 66)
    for nm, key in [("输入基线", "base"), ("v3 原样（缓存uint8）", "v3c"),
                    ("8×8 网格 oracle", "g8"), ("16×16 网格 oracle", "g16"),
                    ("32×32 网格 oracle", "g32"), ("8×8 oracle g∈[1,2.5]", "g8_lo1")]:
        a = np.array(rows[key])
        if key == "base":
            P(f"{nm:28s} {a.mean():9.3f}")
        else:
            P(f"{nm:28s} {a.mean():9.3f} {(a - base).mean():+9.3f} {(a - base)[strong].mean():+9.3f}")
    P("\n解读：16/32 与 8 的差距 = 更细增益网格的额外空间；")
    P("     g8_lo1 与 g8 的差距 = 『只恢复不压低』限制的代价。")
    log.close()


if __name__ == "__main__":
    main()
