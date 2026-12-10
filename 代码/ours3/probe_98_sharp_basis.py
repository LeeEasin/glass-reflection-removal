# -*- coding: utf-8 -*-
"""
探针 98：加锐利基（σ=2/4）能不能救局部残留？

探针 97 显示：用户圈出的区域用 4 基(8/16/32/64) 的局部上界只有 25.71，
而 v5b 已到 23.94 —— 残差的主要成分是 σ=8 的基表达不了的锐利结构。

本探针在同一窗口上比较不同基集合的 oracle：
  A: 4 基 (8,16,32,64)      —— 现状
  B: 6 基 (2,4,8,16,32,64)
  C: 6 基 (4,8,16,32,64,128)
  D: 8 基 (2,4,8,16,32,64,128,256)
同时给出全量 val 前 60 张的对比（看是否整体都受益）。

输出 结果/审计/sharp_basis.txt
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_96_v5_ceiling import imread_cn, psnr

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CASES = ("val_0024.jpg", "val_0064.jpg")
S = 512
SETS = {
    "A: 4基 (8,16,32,64)": (8, 16, 32, 64),
    "B: 6基 (2,4,8,16,32,64)": (2, 4, 8, 16, 32, 64),
    "C: 6基 (4,8,16,32,64,128)": (4, 8, 16, 32, 64, 128),
    "D: 8基 (2..256)": (2, 4, 8, 16, 32, 64, 128, 256),
}


def basis_of(I32, sigmas):
    g = cv2.cvtColor(np.clip(I32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.stack([cv2.GaussianBlur(g, (0, 0), s) for s in sigmas], axis=0)


def oracle_psnr(I32, T32, g, sigmas, reg=1e-4):
    H, W = I32.shape[:2]
    B = basis_of(I32, sigmas)
    K = B.shape[0]
    D = I32 - T32
    area = H * W / (g * g)

    def bm(x):
        return cv2.resize(x.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) * area

    M = np.zeros((g, g, K, K), np.float64)
    for i in range(K):
        for j in range(i, K):
            m = bm(B[i] * B[j]).astype(np.float64)
            M[..., i, j] = m
            M[..., j, i] = m
    V = np.zeros((g, g, K, 3), np.float64)
    for k in range(K):
        for c in range(3):
            V[..., k, c] = bm(B[k] * D[..., c]).astype(np.float64)
    tr = np.trace(M, axis1=2, axis2=3) / K
    M = M + reg * (tr[:, :, None, None] + 1e-6) * np.eye(K)[None, None]
    a = np.linalg.solve(M, V)

    R = np.zeros((H, W, 3), np.float32)
    for k in range(K):
        for c in range(3):
            up = cv2.resize(a[..., k, c].astype(np.float32), (W, H),
                            interpolation=cv2.INTER_LINEAR)
            R[..., c] += up * B[k]
    O = np.clip(I32 - R, 0, 255)
    return psnr(O[4:-4, 4:-4].astype(np.float64), T32[4:-4, 4:-4].astype(np.float64))


def main():
    log = open(os.path.join(OUT, "sharp_basis.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 74)
    P("探针 98：不同基集合的 oracle（1/16 网格，块 64px）")
    P("=" * 74)

    for f in CASES:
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
        Iw = I32[y0:y0 + S, x0:x0 + S]
        Tw = T32[y0:y0 + S, x0:x0 + S]
        p0 = psnr(Iw[4:-4, 4:-4].astype(np.float64), Tw[4:-4, 4:-4].astype(np.float64))
        P(f"\n{f} 反射最强窗口 ({y0},{x0})：输入 {p0:.2f}")
        for name, sig in SETS.items():
            P(f"  局部 oracle  {name:28s}: {oracle_psnr(Iw, Tw, 8, sig):6.2f}")

    # 全量前 60 张（只比 A 与 B，省时间）
    P("\n全量 val 前 60 张（1/16 网格）：")
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))[:60]
    accA, accB = [], []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        accA.append(oracle_psnr(I32, T32, 16, SETS["A: 4基 (8,16,32,64)"]))
        accB.append(oracle_psnr(I32, T32, 16, SETS["B: 6基 (2,4,8,16,32,64)"]))
    P(f"  A 4基 : {np.mean(accA):.3f}")
    P(f"  B 6基 : {np.mean(accB):.3f}   （+{np.mean(accB) - np.mean(accA):.3f}）")
    log.close()


if __name__ == "__main__":
    main()
