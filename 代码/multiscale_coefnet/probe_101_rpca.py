# -*- coding: utf-8 -*-
"""
探针 101：传统方法最后一发——RPCA（鲁棒主成分分析，低秩+稀疏分解）

思路（文献里常见的单帧反射分离）：
  把图像切成 patch 堆成矩阵 M（每个 patch 一列）。
  反射层在同一反射场景下，patch 之间高度相似 → 低秩；
  背景自然图像细节多样 → 稀疏/高秩。
  分解 M = L + S 后，用低秩部分 L 重建出"反射估计"，O = I − α·L。

参数 α 在训练集上选，val 验证。只测这一种（引导滤波/veil 已试过）。
输出 结果/审计/rpca.txt
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, TIN, TGT, VIN, VGT, OUT

S = 512          # 统一缩放到 512 做分解（控制耗时）
PS = 8           # patch 大小
ALPHAS = (0.5, 0.8, 1.0, 1.3)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def rpca_lowrank(img, iters=12):
    """patch 矩阵 RPCA，返回低秩层重建图（与输入同尺寸）"""
    g = img.shape[0]
    n = g // PS
    # 组矩阵
    M = np.zeros((PS * PS * 3, n * n), np.float32)
    col = 0
    for i in range(n):
        for j in range(n):
            p = img[i * PS:(i + 1) * PS, j * PS:(j + 1) * PS]
            M[:, col] = p.reshape(-1)
            col += 1
    m, k = M.shape
    lam = 1.0 / np.sqrt(max(m, k))
    # Inexact ALM
    Y = M / max(np.abs(M).max(), 1e-6)
    L = np.zeros_like(M)
    Sp = np.zeros_like(M)
    mu = 1.25 / np.abs(M).max()
    mu_max = 1e6
    rho = 1.5
    for _ in range(iters):
        # L: 奇异值软阈值
        U, sv, Vt = np.linalg.svd(M - Sp + Y / mu, full_matrices=False)
        svt = np.maximum(sv - 1.0 / mu, 0)
        L = (U * svt) @ Vt
        # S: 逐元素软阈值
        X = M - L + Y / mu
        Sp = np.sign(X) * np.maximum(np.abs(X) - lam / mu, 0)
        Y = Y + mu * (M - L - Sp)
        mu = min(mu * rho, mu_max)
    # 重建
    out = np.zeros((n * PS, n * PS, 3), np.float32)
    col = 0
    for i in range(n):
        for j in range(n):
            out[i * PS:(i + 1) * PS, j * PS:(j + 1) * PS] = L[:, col].reshape(PS, PS, 3)
            col += 1
    return np.clip(out, 0, 255)


def run_one(I, T, alpha):
    h, w = I.shape[:2]
    Is = cv2.resize(I, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
    L = rpca_lowrank(Is)
    O = Is - alpha * L
    O = cv2.resize(np.clip(O, 0, 255), (w, h), interpolation=cv2.INTER_LINEAR)
    Tc = T[4:-4, 4:-4].astype(np.float64)
    Oc = O[4:-4, 4:-4].astype(np.float64)
    return psnr(Oc, Tc)


def main():
    log = open(os.path.join(OUT, "rpca.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 70)
    P("探针 101：RPCA 低秩分解去反射（patch 8×8，512 缩放）")
    P("=" * 70)

    # 训练集选 α
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))[:20]
    acc = {a: [] for a in ALPHAS}
    base_t = []
    for f in tf:
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        base_t.append(psnr(I[4:-4, 4:-4].astype(np.float64), T[4:-4, 4:-4].astype(np.float64)))
        for a in ALPHAS:
            acc[a].append(run_one(I, T, a))
        if len(base_t) % 5 == 0:
            P(f"  训练 {len(base_t)}/{len(tf)} …")

    b = np.mean(base_t)
    P(f"\n训练集（{len(base_t)} 张，输入 {b:.3f}）：")
    best_a, best_g = None, -9e9
    for a in ALPHAS:
        g = np.mean(acc[a]) - b
        P(f"  α={a}: {np.mean(acc[a]):.3f}  ({g:+.3f})")
        if g > best_g:
            best_g, best_a = g, a

    # val 验证
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))[:60]
    base_v, v_psnr = [], []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        base_v.append(psnr(I[4:-4, 4:-4].astype(np.float64), T[4:-4, 4:-4].astype(np.float64)))
        v_psnr.append(run_one(I, T, best_a))
        if len(base_v) % 15 == 0:
            P(f"  val {len(base_v)}/{len(vf)} …")

    P(f"\nval（{len(base_v)} 张）：输入 {np.mean(base_v):.3f} / RPCA(α={best_a}) "
      f"{np.mean(v_psnr):.3f}  ({np.mean(v_psnr) - np.mean(base_v):+.3f})")
    P("对照：v3 +2.447 / v5b +3.300")
    log.close()


if __name__ == "__main__":
    main()
