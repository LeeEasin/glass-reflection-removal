# -*- coding: utf-8 -*-
"""
诊断：乙方案（多尺度基 + 系数网格）的增益上限到底是多少？

乙方案实测只有 +0.553，但 P3 的 oracle 上界是 +1.412。差距来自哪里？
分三种情况测：
  D1 oracle 逐块系数（每块 4 个系数用最小二乘求最优，不平滑）
  D2 同 D1 但对系数图做平滑（避免块边界断裂）
  D3 oracle 逐图单组系数（P3 的复现，作为对照）

如果 D1/D2 也只有 +0.6 左右 => 参数化本身表达力不足，与网络无关
如果 D1/D2 能到 +1.3 以上 => 网络没学好，改进训练即可

结论写入 结果/审计/coefnet_ceiling.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
SIGMAS = (8, 16, 32, 64)
GRIDS = (8, 16, 32)


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def basis_stack(gray):
    return np.stack([cv2.GaussianBlur(gray, (0, 0), s) for s in SIGMAS], axis=0)


def solve_block_coef(I_gray, T_gray, grid, smooth=0):
    """逐块最小二乘求 4 个系数，返回 (4,grid,grid) 系数图"""
    h, w = I_gray.shape
    B = basis_stack(I_gray)                 # (4,h,w)
    R_target = (I_gray - T_gray)            # 目标反射层（灰阶）
    bh, bw = h // grid, w // grid
    coef = np.zeros((len(SIGMAS), grid, grid), dtype=np.float32)
    for gy in range(grid):
        for gx in range(grid):
            ys, ye = gy * bh, (gy + 1) * bh
            xs, xe = gx * bw, (gx + 1) * bw
            A = B[:, ys:ye, xs:xe].reshape(len(SIGMAS), -1).T      # (N,4)
            r = R_target[ys:ye, xs:xe].reshape(-1)                 # (N,)
            # 最小二乘（带极小正则，防止病态）
            AtA = A.T @ A + 1e-3 * np.eye(len(SIGMAS))
            Atb = A.T @ r
            coef[:, gy, gx] = np.linalg.solve(AtA, Atb)
    if smooth > 0:
        for k in range(len(SIGMAS)):
            coef[k] = cv2.GaussianBlur(coef[k], (0, 0), smooth)
    return coef


def rebuild(I_gray, coef, out_hw):
    h, w = out_hw
    B = basis_stack(I_gray)
    up = np.stack([cv2.resize(coef[k], (w, h), interpolation=cv2.INTER_LINEAR)
                   for k in range(len(SIGMAS))], axis=0)
    return (up * B).sum(axis=0)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "coefnet_ceiling.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("乙方案参数化的理论上限（oracle 逐块系数）")
    P("=" * 80)

    res = {}
    for g in GRIDS:
        res[(g, 0)] = []
        res[(g, 1)] = []
    res["per_image"] = []
    base_all = []

    for k, f in enumerate(files):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gi.shape
        n = I.size
        p0 = psnr(float(((I.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)
        base_all.append(p0)

        for g in GRIDS:
            for sm in (0, 1.0):
                coef = solve_block_coef(gi, gt, g, smooth=sm)
                R = rebuild(gi, coef, (h, w))
                O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
                p = psnr(float(((O.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)
                res[(g, sm)].append(p - p0)

        # 对照：逐图单组系数（P3 复现）
        B = basis_stack(gi).reshape(len(SIGMAS), -1).T
        r = (gi - gt).reshape(-1)
        AtA = B.T @ B + 1e-3 * np.eye(len(SIGMAS))
        coef = np.linalg.solve(AtA, B.T @ r)
        R = (basis_stack(gi) * coef[:, None, None]).sum(axis=0)
        O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
        p = psnr(float(((O.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)
        res["per_image"].append(p - p0)

        if (k + 1) % 60 == 0:
            P(f"  已处理 {k + 1}/{len(files)} …")

    base_all = np.array(base_all)
    P(f"\n样本 {len(base_all)} 张，输入基线 {base_all.mean():.2f} dB")

    P(f"\n{'方案':34s} {'增益':>9s} {'变差张数':>8s}")
    P("-" * 56)
    P(f"{'D3 逐图单组系数（P3 复现）':34s} {np.mean(res['per_image']):+9.3f} "
      f"{int((np.array(res['per_image']) < -0.1).sum()):8d}")
    for g in GRIDS:
        for sm, tag in [(0, "不平滑"), (1.0, "系数平滑")]:
            v = np.array(res[(g, sm)])
            P(f"{f'D1/D2 {g}×{g} 网格 {tag}':34s} {v.mean():+9.3f} {int((v < -0.1).sum()):8d}")

    P("\n对照：乙方案（网络预测 16×16 系数）实测 +0.553 dB")
    P("结论判读：")
    P("  若上面最好值 ≈ +0.6 → 参数化表达力不足，与网络无关")
    P("  若上面最好值 ≥ +1.3 → 网络没学好，改进训练/网格即可")

    log.close()


if __name__ == "__main__":
    main()