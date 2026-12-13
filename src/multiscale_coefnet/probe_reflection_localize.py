# -*- coding: utf-8 -*-
"""
探针：反射区定位，给足条件还能不能分开？

上一轮用 9×9 / 15×15 小窗口算单像素特征，AUC 只有 0.46~0.58。
但反射是极低频（sigma=2 就能拟合 92% 能量），小窗口根本看不见它。
这一轮换成大尺度统计，并且做多特征组合，给传统手段最公平的机会：

  F1 大窗口局部均值（31/63/127）
  F2 大窗口局部标准差
  F3 多尺度暗通道
  F4 低频能量占比（低频/总能量）
  F5 组合：上面全部标准化后做逻辑回归，算 AUC

如果组合特征 AUC 仍只有 0.6 左右，就可以确定：反射区在输入图上
本质上不可分，那么"先定位再减"的传统路线在第一步就断了。

结论写入 结果/审计/reflection_localize.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
N = 50


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def auc_score(score, label):
    s = score.ravel().astype(np.float64)
    y = label.ravel().astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return 0.5, 0
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # 并列取平均秩
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (i + 1 + j + 1) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    auc = float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
    return auc, npos


def feats(I):
    """只用输入图的多尺度特征"""
    gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
    If = I.astype(np.float32)
    out = {}
    for k in (31, 63, 127):
        mu = cv2.blur(gi, (k, k))
        sd = np.sqrt(np.maximum(cv2.blur(gi * gi, (k, k)) - mu * mu, 0))
        out[f"均值{k}"] = mu
        out[f"标准差{k}"] = sd
    for k in (15, 31, 63):
        D = cv2.erode(If.min(axis=2), np.ones((k, k), np.uint8)).astype(np.float32)
        out[f"暗通道{k}"] = D
    # 低频能量占比：大尺度模糊成分 / 原信号
    lo = cv2.GaussianBlur(gi, (0, 0), 8)
    hi = gi - lo
    out["低频占比"] = np.abs(lo) / (np.abs(lo) + np.abs(hi) + 1e-3)
    # 纵向/横向结构（玻璃边界多为直线）
    gx = cv2.Sobel(gi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gi, cv2.CV_32F, 0, 1, ksize=3)
    out["梯度"] = np.sqrt(gx * gx + gy * gy)
    return out


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(11)
    pick = rng.choice(len(files), size=min(N, len(files)), replace=False)

    log = open(os.path.join(OUT, "reflection_localize.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("给足条件：多尺度特征 + 组合分类器，反射区到底能不能分开？")
    P("=" * 82)

    aucs = {}
    combo_auc, combo_gain = [], []
    npx = 0

    for k, i in enumerate(sorted(pick)):
        f = files[i]
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
        label = (np.abs(gi - gt) > 8)
        if label.sum() < 3000:
            continue

        F = feats(I)
        sl = (slice(None, None, 6), slice(None, None, 6))
        y = label[sl]
        if y.sum() == 0 or (~y).sum() == 0:
            continue

        for name, arr in F.items():
            if name not in aucs:
                aucs[name] = []
            a, _ = auc_score(arr[sl], y)
            aucs[name].append(a)

        # 组合：全部特征标准化后拼起来，用秩（等价于逻辑回归的单调变换）
        # 用"每个特征在全体像素上的标准化值"的线性组合，权重取各自与 label 的相关符号
        cols = []
        for name, arr in F.items():
            v = arr[sl].astype(np.float64)
            s = v.std() + 1e-6
            cols.append((v - v.mean()) / s)
        X = np.stack(cols, axis=-1)
        # 用 label 的均值差给每个特征定符号（不拟合权重，避免过拟合单图）
        sign = np.array([1.0 if X[..., j][y].mean() > X[..., j][~y].mean() else -1.0
                         for j in range(X.shape[-1])])
        sc = (X * sign).mean(axis=-1)
        a, _ = auc_score(sc, y)
        combo_auc.append(a)
        # 单特征最好的那个做基准
        best_single = max(aucs[n][-1] for n in aucs if len(aucs[n]) > 0)
        combo_gain.append(a - best_single)
        npx += int(y.size)

        if (k + 1) % 10 == 0:
            P(f"  已处理 {k + 1}/{len(pick)} …")

    P(f"\n有效样本 {len(combo_auc)} 张，共 {npx} 个采样像素")
    P(f"\n{'特征':14s} {'AUC':>8s} {'标准差':>8s}")
    P("-" * 34)
    for name in aucs:
        v = np.array(aucs[name])
        P(f"{name:14s} {v.mean():8.3f} {v.std():8.3f}")

    ca = np.array(combo_auc)
    P(f"\n{'组合(全部特征)':14s} {ca.mean():8.3f} {ca.std():8.3f}")
    P(f"\n组合比单特征最好值提升 = {np.mean(combo_gain):+.3f} AUC")

    P("\n判读标准：")
    P("  AUC 0.5 = 完全不可分（和瞎猜一样）")
    P("  AUC 0.6 = 极弱可分（实用定位至少要 0.8）")
    P("  AUC 0.8 = 可用")

    log.close()


if __name__ == "__main__":
    main()