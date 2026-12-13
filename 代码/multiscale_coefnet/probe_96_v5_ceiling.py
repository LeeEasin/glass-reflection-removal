# -*- coding: utf-8 -*-
"""
探针 96：v5 架构的天花板（同族基 + 不同系数网格分辨率，oracle）

问题：用户圈出 v5 输出里残留的反射斑块，问"还有很多没消除"。
要先分清是**训练不够**还是**架构表示不了**。

做法：用与 v5 完全相同的 4 个高斯基，但在每张 val 图上按块做最小二乘
（用真值 D = I − T），得到"同族基在不同网格分辨率下的 oracle 上界"：
  1/32 网格（32px 块，类 v3 的粗尺度）
  1/16 网格（64px 块，= v5 的网格）
  1/8  网格（128px 块）
  1/4  网格（256px 块，接近逐块自由）
每块解 3 通道 × 4 尺度的系数，重建 R 后算 PSNR。

结果写入 结果/审计/v5_ceiling.txt
"""
import os
import sys
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
SIGMAS = (8, 16, 32, 64)
CROP = 4


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def basis_of(I32):
    g = cv2.cvtColor(np.clip(I32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.stack([cv2.GaussianBlur(g, (0, 0), s) for s in SIGMAS], axis=0)


def oracle_psnr(I32, T32, g):
    """在 g×g 网格上逐块最小二乘拟合彩色反射层，返回裁剪后的 PSNR"""
    H, W = I32.shape[:2]
    B = basis_of(I32)                       # (4,H,W)
    D = I32 - T32                           # (H,W,3)
    area = H * W / (g * g)

    def bm(x):
        return cv2.resize(x.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) * area

    # 正规方程 M (g,g,4,4) 与 V (g,g,4,3)
    M = np.zeros((g, g, 4, 4), np.float64)
    for i in range(4):
        for j in range(i, 4):
            m = bm(B[i] * B[j]).astype(np.float64)
            M[..., i, j] = m
            M[..., j, i] = m
    V = np.zeros((g, g, 4, 3), np.float64)
    for k in range(4):
        for c in range(3):
            V[..., k, c] = bm(B[k] * D[..., c]).astype(np.float64)

    # 轻微正则，防奇异
    tr = np.trace(M, axis1=2, axis2=3) / 4.0
    reg = 1e-4 * (tr[:, :, None, None] + 1e-6)
    M = M + reg * np.eye(4)[None, None]
    a = np.linalg.solve(M, V)               # (g,g,4,3)

    R = np.zeros((H, W, 3), np.float32)
    for k in range(4):
        for c in range(3):
            up = cv2.resize(a[..., k, c].astype(np.float32), (W, H),
                            interpolation=cv2.INTER_LINEAR)
            R[..., c] += up * B[k]
    O = np.clip(I32 - R, 0, 255)
    return psnr(O[CROP:-CROP, CROP:-CROP].astype(np.float64),
                T32[CROP:-CROP, CROP:-CROP].astype(np.float64))


def main():
    log = open(os.path.join(OUT, "v5_ceiling.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 74)
    P("探针 96：v5 架构天花板（同族 4 高斯基，不同网格分辨率的逐块 oracle）")
    P("=" * 74)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    GS = [32, 16, 8, 4]
    acc = {g: [] for g in GS}
    base_l = []
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        base_l.append(psnr(I32[CROP:-CROP, CROP:-CROP].astype(np.float64),
                           T32[CROP:-CROP, CROP:-CROP].astype(np.float64)))
        for g in GS:
            acc[g].append(oracle_psnr(I32, T32, g))
        if (k + 1) % 50 == 0:
            P(f"  {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    P(f"\n输入基线: {base.mean():.3f}")
    for g in GS:
        a = np.array(acc[g])
        px = 1024 // g
        P(f"  1/{g:2d} 网格（块 {px:4d}px）oracle: {a.mean():.3f}  "
          f"({a.mean() - base.mean():+.3f})")
    P("\n对照实测：v3 31.511 (+2.447) / v5 32.239 (+3.175)")
    log.close()


if __name__ == "__main__":
    main()
