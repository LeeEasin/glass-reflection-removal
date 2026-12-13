# -*- coding: utf-8 -*-
"""
探针 104：强反射窗口的局部理论上界（扩样版）

探针 97/98 只在 val_0024、val_0064 两个窗口上算过局部 oracle，
样本量不足以支撑一般结论。本探针把口径固定为：
  · 取全图平均 |I-T| 最大的 15 张验证图
  · 每张取反射最强的 512×512 窗口（步长 64，与 97/98 相同）
  · 1/16 网格（块 64 px）、逐块真值最小二乘、reg=1e-4
  · 同时给出阶段三（v5c，s=0.7）在同一窗口上的实测 PSNR
输出 结果/审计/strong_windows.txt
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, VIN, VGT, DEV
from coefnet_v5_train import psnr_ab
from coefnet_v5c_train import CoefNetV5C, multiscale6

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
N_IMG = 15
S = 512
CROP = 4
S_THIN = 0.7
SETS = {
    "4基(8-64)": (8, 16, 32, 64),
    "6基(2-64)": (2, 4, 8, 16, 32, 64),
    "8基(2-256)": (2, 4, 8, 16, 32, 64, 128, 256),
}


def basis_of(I32, sigmas):
    g = cv2.cvtColor(np.clip(I32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.stack([cv2.GaussianBlur(g, (0, 0), s) for s in sigmas], axis=0)


def oracle_psnr(I32, T32, g, sigmas, reg=1e-4):
    """窗口内 g×g 块逐块真值最小二乘（与探针 98 完全同口径）"""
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
    return psnr_ab(O[CROP:-CROP, CROP:-CROP].astype(np.float64),
                   T32[CROP:-CROP, CROP:-CROP].astype(np.float64))


def best_window(I32, T32):
    h, w = I32.shape[:2]
    Dm = np.abs(I32 - T32).mean(2)
    best, pos = -1.0, (0, 0)
    for y in range(0, h - S + 1, 64):
        for x in range(0, w - S + 1, 64):
            v = float(Dm[y:y + S, x:x + S].mean())
            if v > best:
                best, pos = v, (y, x)
    return pos


def main():
    log = open(os.path.join(OUT, "strong_windows.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 88)
    P("探针 104：强反射窗口的局部理论上界（15 张图 × 每图最强 512² 窗口）")
    P("1/16 网格，块 64 px，逐块真值最小二乘，reg=1e-4；阶段三为 v5c，s=0.7")
    P("=" * 88)

    # ---- 选强图：全图平均 |I-T| 最大 ----
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    energy = []
    for f in files:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        energy.append((float(np.abs(I.astype(np.float32) - T.astype(np.float32)).mean()), f))
    energy.sort(reverse=True)
    picks = [f for _, f in energy[:N_IMG]]
    P(f"按全图平均 |I−T| 选前 {N_IMG} 张：" + "、".join(picks))

    net = CoefNetV5C().to(DEV)
    net.thin.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5c_thin.pth"),
                                        map_location=DEV, weights_only=True))
    net.eval()

    rows = []
    P("\n%-14s %-10s %7s %7s %7s %7s %7s %6s %6s" %
      ("图片", "窗口", "输入", "阶段三", "oracle4", "oracle6", "oracle8", "g4", "g6"))
    for f in picks:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        h, w = I32.shape[:2]
        if h < S or w < S:
            P(f"{f} 尺寸 {w}×{h} 小于 {S}，跳过")
            continue
        y0, x0 = best_window(I32, T32)
        Iw = I32[y0:y0 + S, x0:x0 + S]
        Tw = T32[y0:y0 + S, x0:x0 + S]

        gray = cv2.cvtColor(np.clip(Iw, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        b6 = torch.from_numpy(multiscale6(gray)[None]).float().to(DEV)
        X = torch.from_numpy(Iw.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        with torch.no_grad():
            R5b = net.base(X, b6[:, 2:].contiguous())
            dt = net.thin(X)
            du = F.interpolate(dt, size=(S, S), mode="bilinear", align_corners=False)
            du = du.view(1, 3, 2, S, S)
            R = R5b + S_THIN * (du * b6[:, None, :2]).sum(2)
        O = np.clip(Iw - R[0].permute(1, 2, 0).cpu().numpy(), 0, 255)

        pin = psnr_ab(Iw[CROP:-CROP, CROP:-CROP].astype(np.float64),
                      Tw[CROP:-CROP, CROP:-CROP].astype(np.float64))
        p3 = psnr_ab(O[CROP:-CROP, CROP:-CROP].astype(np.float64),
                     Tw[CROP:-CROP, CROP:-CROP].astype(np.float64))
        o4 = oracle_psnr(Iw, Tw, 8, SETS["4基(8-64)"])
        o6 = oracle_psnr(Iw, Tw, 8, SETS["6基(2-64)"])
        o8 = oracle_psnr(Iw, Tw, 8, SETS["8基(2-256)"])
        rows.append((f, pin, p3, o4, o6, o8))
        P("%-14s %-10s %7.2f %7.2f %7.2f %7.2f %7.2f %+6.2f %+6.2f" %
          (f, f"({y0},{x0})", pin, p3, o4, o6, o8, o4 - p3, o6 - p3))

    if rows:
        arr = np.array([[r[1], r[2], r[3], r[4], r[5]] for r in rows], dtype=np.float64)
        names = ["输入", "阶段三", "oracle4", "oracle6", "oracle8"]
        P("\n" + "=" * 60)
        P("统计（n=%d）" % len(rows))
        P("%-8s %8s %8s %8s %8s %8s" % ("量", "均值", "中位", "p25", "p75", "最小/最大"))
        for i, nm in enumerate(names):
            v = arr[:, i]
            P("%-8s %8.2f %8.2f %8.2f %8.2f %6.2f/%.2f" %
              (nm, v.mean(), np.median(v), np.percentile(v, 25), np.percentile(v, 75), v.min(), v.max()))
        g4 = arr[:, 2] - arr[:, 1]
        g6 = arr[:, 3] - arr[:, 1]
        P("\noracle4 − 阶段三：均值 %+.2f，中位 %+.2f，p25 %+.2f，p75 %+.2f，最小 %+.2f，最大 %+.2f" %
          (g4.mean(), np.median(g4), np.percentile(g4, 25), np.percentile(g4, 75), g4.min(), g4.max()))
        P("oracle6 − 阶段三：均值 %+.2f，中位 %+.2f，p25 %+.2f，p75 %+.2f，最小 %+.2f，最大 %+.2f" %
          (g6.mean(), np.median(g6), np.percentile(g6, 25), np.percentile(g6, 75), g6.min(), g6.max()))
        P("oracle6 − oracle4：均值 %+.2f，中位 %+.2f" %
          ((arr[:, 3] - arr[:, 2]).mean(), np.median(arr[:, 3] - arr[:, 2])))
    log.close()


if __name__ == "__main__":
    main()
