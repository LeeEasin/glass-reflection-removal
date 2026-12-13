# -*- coding: utf-8 -*-
"""
探针：逐像素 AUC 只有 0.69，但如果反射是"成片的"，空间平滑后应该大幅提升。

物理依据：玻璃反射是整块区域（车窗、橱窗、玻璃门），不是零散像素。
所以判断"这块区域"比判断"这个像素"容易得多。
若平滑后 AUC 明显上升，说明可行路线是"区域级分割"而不是"逐像素检测"。

测三个：
  S0 原始组合得分
  S1 组合得分做大尺度平滑（sigma 16/32/64）
  S2 先取 top-K% 再平滑（模拟阈值 + 区域生长）

结论写入 结果/审计/reflection_spatial.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
N = 40
SIG = [8, 16, 32, 64]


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
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def feats(I):
    gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
    If = I.astype(np.float32)
    out = []
    for k in (31, 63, 127):
        mu = cv2.blur(gi, (k, k))
        sd = np.sqrt(np.maximum(cv2.blur(gi * gi, (k, k)) - mu * mu, 0))
        out += [mu, sd]
    for k in (15, 31, 63):
        out.append(cv2.erode(If.min(axis=2), np.ones((k, k), np.uint8)).astype(np.float32))
    gx = cv2.Sobel(gi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gi, cv2.CV_32F, 0, 1, ksize=3)
    out.append(np.sqrt(gx * gx + gy * gy))
    return out


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(11)
    pick = rng.choice(len(files), size=min(N, len(files)), replace=False)

    log = open(os.path.join(OUT, "reflection_spatial.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("空间平滑能不能救活定位？")
    P("=" * 80)

    r0, r1, r2 = [], {s: [] for s in SIG}, []
    iou_recall = {s: [] for s in SIG}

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
        X = []
        for arr in F:
            v = arr.astype(np.float64)
            X.append((v - v.mean()) / (v.std() + 1e-6))
        X = np.stack(X, axis=-1)
        sign = np.array([1.0 if X[..., j][label].mean() > X[..., j][~label].mean() else -1.0
                         for j in range(X.shape[-1])])
        sc = (X * sign).mean(axis=-1).astype(np.float32)
        sc = cv2.normalize(sc, None, 0, 1, cv2.NORM_MINMAX)

        sl = (slice(None, None, 6), slice(None, None, 6))
        y = label[sl]
        if y.sum() == 0 or (~y).sum() == 0:
            continue
        r0.append(auc_score(sc[sl], y))

        for s in SIG:
            ss = cv2.GaussianBlur(sc, (0, 0), s)
            ss = cv2.normalize(ss, None, 0, 1, cv2.NORM_MINMAX)
            r1[s].append(auc_score(ss[sl], y))
            # 阈值后与真值的 recall（模拟"选出反射区"）
            thr = np.percentile(ss, 100 * (1 - label.mean()))
            pred = ss > thr
            rec = float((pred & label).sum() / max(label.sum(), 1))
            iou_recall[s].append(rec)

        if (k + 1) % 10 == 0:
            P(f"  已处理 {k + 1}/{len(pick)} …")

    P(f"\n有效样本 {len(r0)} 张")
    P(f"\n{'版本':16s} {'AUC':>8s} {'std':>7s} {'同面积下的召回率':>14s}")
    P("-" * 52)
    P(f"{'S0 原始':16s} {np.mean(r0):8.3f} {np.std(r0):7.3f} {'—':>14s}")
    for s in SIG:
        P(f"{'S1 平滑 sigma=' + str(s):16s} {np.mean(r1[s]):8.3f} {np.std(r1[s]):7.3f} "
          f"{np.mean(iou_recall[s]) * 100:13.1f}%")

    P("\n判读：AUC≥0.8 且召回≥70% 才算能用于分割")
    log.close()


if __name__ == "__main__":
    main()