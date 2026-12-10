# -*- coding: utf-8 -*-
"""探针：把输入 / GT / 两者差异画在一起，肉眼判断图像性质"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VAL_IN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VAL_GT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def lab(img, txt):
    """左上角写编号"""
    img = img.copy()
    cv2.rectangle(img, (0, 0), (150, 34), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def heat(diff):
    """差异图：放大 4 倍映射到热色"""
    g = np.abs(diff).mean(axis=2)
    g = np.clip(g * 4.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(g, cv2.COLORMAP_JET)


def panel(files, out_name, crop=None, zoom=1.0):
    """每张图一行：输入 | GT | 差异热图"""
    rows = []
    for f in files:
        a = imread_cn(os.path.join(VAL_IN, f))
        b = imread_cn(os.path.join(VAL_GT, f))
        if a is None or b is None:
            continue
        if crop is not None:
            y, x, s = crop
            a = a[y:y + s, x:x + s]
            b = b[y:y + s, x:x + s]
        d = a.astype(np.float32) - b.astype(np.float32)
        m = float(np.abs(d).mean())
        a, b, h = lab(a, f"{f} in"), lab(b, f"GT"), lab(heat(d), f"|D| x4 = {m:.1f}")
        row = np.hstack([a, b, h])
        if zoom != 1.0:
            row = cv2.resize(row, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        rows.append(row)
    if not rows:
        print("没有可用行")
        return
    w = min(r.shape[1] for r in rows)
    rows = [r[:, :w] for r in rows]
    grid = np.vstack(rows)
    # 太大就缩到宽 1500
    if grid.shape[1] > 1500:
        s = 1500.0 / grid.shape[1]
        grid = cv2.resize(grid, None, fx=s, fy=s)
    imwrite_cn(os.path.join(OUT, out_name), grid)
    print("已写", out_name, grid.shape)


if __name__ == "__main__":
    strong = ["val_0024.jpg", "val_0015.jpg", "val_0011.jpg", "val_0010.jpg"]
    weak = ["val_0001.jpg", "val_0002.jpg", "val_0005.jpg", "val_0025.jpg"]
    panel(strong, "real_check_strong.png", zoom=0.5)
    panel(weak, "real_check_weak.png", zoom=0.5)
    # 局部放大：看 GT 的纹理有没有"涂抹/AI 重绘"痕迹
    panel(["val_0024.jpg", "val_0015.jpg"], "real_check_zoom.png",
          crop=(380, 380, 320), zoom=1.2)