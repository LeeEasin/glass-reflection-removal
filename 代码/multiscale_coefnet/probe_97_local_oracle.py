# -*- coding: utf-8 -*-
"""
探针 97：用户圈出区域的"局部 oracle"——这块到底能不能被 4 个高斯基表示？

做法：在 val_0024 / val_0064 反射最强的 512×512 窗口内，
用与 v5 相同的 4 个高斯基做逐块最小二乘（用真值），比较 1/16 与 1/32 网格，
看这块区域的理论上界。

输出 结果/审计/local_oracle.txt
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_96_v5_ceiling import imread_cn, psnr, basis_of

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CASES = ("val_0024.jpg", "val_0064.jpg")
S = 512


def oracle_local(I32, T32, g):
    """窗口内 g×g 块逐块最小二乘（与 v5 同族基），返回裁剪后的 PSNR"""
    H, W = I32.shape[:2]
    B = basis_of(I32)
    D = I32 - T32
    area = H * W / (g * g)

    def bm(x):
        return cv2.resize(x.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) * area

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
    tr = np.trace(M, axis1=2, axis2=3) / 4.0
    M = M + 1e-4 * (tr[:, :, None, None] + 1e-6) * np.eye(4)[None, None]
    a = np.linalg.solve(M, V)

    R = np.zeros((H, W, 3), np.float32)
    for k in range(4):
        for c in range(3):
            up = cv2.resize(a[..., k, c].astype(np.float32), (W, H),
                            interpolation=cv2.INTER_LINEAR)
            R[..., c] += up * B[k]
    O = np.clip(I32 - R, 0, 255)
    return psnr(O[4:-4, 4:-4].astype(np.float64), T32[4:-4, 4:-4].astype(np.float64))


def main():
    log = open(os.path.join(OUT, "local_oracle.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 66)
    P("探针 97：用户圈出窗口的局部 oracle（4 个高斯基能表示多少）")
    P("=" * 66)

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
        o16 = oracle_local(Iw, Tw, 8)     # 64px 块 = v5 的网格
        o32 = oracle_local(Iw, Tw, 16)    # 32px 块
        P(f"{f} 窗口 ({y0},{x0})")
        P(f"  输入 {p0:6.2f} | v3 22.50 / v5b 23.94 | 局部 oracle 1/16: {o16:6.2f}  1/32: {o32:6.2f}")

    log.close()


if __name__ == "__main__":
    main()
