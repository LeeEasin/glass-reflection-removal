# -*- coding: utf-8 -*-
"""
探针：换一批"没测过的"指标，看反射区是否在某个维度上可分。

已测过且无效：灰度、局部对比度、梯度幅度、拉普拉斯、频域功率谱、暗通道。
本轮换成下面这些——都对应真实的物理/感知差异：

  1. 局部模糊度（Levin & Weiss 2011 的核心先验：反射通常比透射更"离焦"）
     用多尺度梯度衰减比衡量：清晰边缘在小尺度上梯度大、大尺度上衰减快
  2. 结构张量相干性（反射是镜像，方向性可能与背景不同）
  3. 色度 Lab a/b（反射往往是灰白/无色，会拉低饱和度）
  4. 梯度分布峰度（反射叠加会让梯度分布更"平"或更"尖"）
  5. 局部熵（纹理复杂度）
  6. 相对梯度（局部梯度 / 全局梯度，消除"这张图本身纹理多"的干扰）
  7. 色偏：反射可能带来通道间偏移

每个指标逐像素算 AUC（0.5=瞎猜，0.8=可用）。

结论写入 结果/审计/deeper_features.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
N = 40


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def auc_score(score, label):
    s = score.ravel().astype(np.float64)
    y = label.ravel().astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def gmag(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def feats(I):
    gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = {}

    # 1 局部模糊度：小尺度梯度 / 大尺度梯度
    #    清晰区：小尺度梯度大 → 比值高；模糊区：比值接近 1
    g0 = gmag(cv2.GaussianBlur(gi, (0, 0), 0.7))
    g3 = gmag(cv2.GaussianBlur(gi, (0, 0), 3.0))
    out["模糊度(小/大梯度)"] = g0 / (g3 + 2.0)
    g6 = gmag(cv2.GaussianBlur(gi, (0, 0), 6.0))
    out["模糊度(中/大梯度)"] = g3 / (g6 + 2.0)

    # 2 结构张量相干性
    gx = cv2.Sobel(gi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gi, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.blur(gx * gx, (9, 9))
    Jyy = cv2.blur(gy * gy, (9, 9))
    Jxy = cv2.blur(gx * gy, (9, 9))
    tmp = np.sqrt(np.maximum((Jxx - Jyy) ** 2 + 4 * Jxy * Jxy, 0))
    l1 = (Jxx + Jyy + tmp) / 2 + 1e-6
    l2 = (Jxx + Jyy - tmp) / 2
    out["相干性"] = np.clip((l1 - l2) / l1, 0, 1)

    # 3 色度
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    out["色度"] = np.sqrt(a * a + b * b)
    out["色度a"] = np.abs(a)
    out["色度b"] = np.abs(b)

    # 4 梯度分布峰度（大窗口内）
    m = gmag(gi)
    mu = cv2.blur(m, (31, 31))
    d = m - mu
    v = cv2.blur(d * d, (31, 31)) + 1e-6
    out["梯度峰度"] = cv2.blur(d ** 4, (31, 31)) / (v * v)

    # 5 局部熵
    gi8 = gi.astype(np.uint8)
    ent = np.zeros_like(gi)
    for k in (5, 15):
        e = np.zeros_like(gi)
        # 用 4bit 量化的直方图近似算局部熵，速度优先
        q = (gi8 >> 4).astype(np.uint8)
        nbin = 16
        for v_ in range(nbin):
            msk = (q == v_).astype(np.float32)
            e += -cv2.blur(msk, (k, k)) * np.log2(cv2.blur(msk, (k, k)) + 1e-9)
        out[f"局部熵{k}"] = e

    # 6 相对梯度
    out["相对梯度"] = m / (np.mean(m) + 1e-6)

    # 7 通道间色偏
    B, G, R = I[:, :, 0].astype(np.float32), I[:, :, 1].astype(np.float32), I[:, :, 2].astype(np.float32)
    out["色偏RG"] = np.abs(R - G)
    out["色偏BG"] = np.abs(B - G)

    return out


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(23)
    pick = rng.choice(len(files), size=min(N, len(files)), replace=False)

    log = open(os.path.join(OUT, "deeper_features.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("换一批新指标：反射区在哪个维度上可分？")
    P("=" * 80)

    aucs = {}
    cnt = 0
    for k, i in enumerate(sorted(pick)):
        f = files[i]
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
        label = np.abs(gi - gt) > 8
        if label.sum() < 3000:
            continue

        F = feats(I)
        sl = (slice(None, None, 6), slice(None, None, 6))
        y = label[sl]
        if y.sum() == 0 or (~y).sum() == 0:
            continue
        for name, arr in F.items():
            aucs.setdefault(name, []).append(auc_score(arr[sl], y))
        cnt += 1
        if (k + 1) % 10 == 0:
            P(f"  已处理 {k + 1}/{len(pick)} …")

    P(f"\n有效样本 {cnt} 张")
    P(f"\n{'指标':24s} {'AUC':>8s} {'std':>7s} {'方向':>6s}")
    P("-" * 50)
    rows = []
    for name, v in aucs.items():
        m = float(np.mean(v))
        rows.append((m, name, float(np.std(v))))
    rows.sort(reverse=True)
    for m, name, s in rows:
        d = "正向" if m > 0.5 else "反向"
        P(f"{name:24s} {m:8.3f} {s:7.3f} {d:>6s}")

    P("\n判据：AUC≥0.8 可用；0.6~0.7 极弱；<0.5 反向（越大越不像反射）")

    log.close()


if __name__ == "__main__":
    main()