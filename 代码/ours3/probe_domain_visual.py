# -*- coding: utf-8 -*-
"""生成报告用图：反射区只在"亮度"上不同，梯度/拉普拉斯几乎一样"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def norm_show(g, lo=None, hi=None):
    """归一化到 0~255 便于观察"""
    lo = g.min() if lo is None else lo
    hi = g.max() if hi is None else hi
    return np.clip((g - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def lab(img, txt, color=(255, 255, 255)):
    img = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(img, (0, 0), (200, 32), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def row_for(fname, crop=None, zoom=0.42):
    I = imread_cn(os.path.join(VIN, fname))
    T = imread_cn(os.path.join(VGT, fname))
    if crop:
        y, x, s = crop
        I, T = I[y:y + s, x:x + s], T[y:y + s, x:x + s]
    gi, gt = gray(I), gray(T)

    D = gi - gt
    gx1 = cv2.Sobel(gi, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(gi, cv2.CV_32F, 0, 1, ksize=3)
    m1 = np.sqrt(gx1 ** 2 + gy1 ** 2)
    gx2 = cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3)
    m2 = np.sqrt(gx2 ** 2 + gy2 ** 2)

    l1 = np.abs(cv2.Laplacian(gi, cv2.CV_32F, ksize=3))
    l2 = np.abs(cv2.Laplacian(gt, cv2.CV_32F, ksize=3))

    # 用同一色阶范围显示，保证"看起来差不多"是真的差不多
    gmax = max(m1.max(), m2.max())
    lmax = max(l1.max(), l2.max())

    cells = [
        lab(I, f"{fname} 输入"),
        lab(T, "真值 GT"),
        lab(norm_show(D, -25, 25), f"亮度差 I-T  均值{D.mean():+.1f}"),
        lab(norm_show(m1, 0, gmax), "输入 梯度"),
        lab(norm_show(m2, 0, gmax), "真值 梯度"),
        lab(norm_show(m1 - m2, -gmax * 0.5, gmax * 0.5), "梯度差"),
        lab(norm_show(l1, 0, lmax), "输入 拉普拉斯"),
        lab(norm_show(l2, 0, lmax), "真值 拉普拉斯"),
        lab(norm_show(l1 - l2, -lmax * 0.5, lmax * 0.5), "拉普拉斯差"),
    ]
    cells = [cv2.resize(c, None, fx=zoom, fy=zoom) for c in cells]
    r1 = np.hstack(cells[:3])
    r2 = np.hstack(cells[3:6])
    r3 = np.hstack(cells[6:9])
    return np.vstack([r1, r2, r3])


if __name__ == "__main__":
    rows = [row_for("val_0024.jpg"), row_for("val_0015.jpg"), row_for("val_0006.jpg")]
    w = min(r.shape[1] for r in rows)
    grid = np.vstack([r[:, :w] for r in rows])
    imwrite_cn(os.path.join(OUT, "reflection_domain_compare.png"), grid)
    print("已写 reflection_domain_compare.png", grid.shape)