# 探针60：去除后"反射区和周围亮度对不齐"的接缝消除（归一化卷积求周围亮度，再按掩膜融合）
# 现象（探针58/59）：反射斑块内部残留亮度比周围高/低，边界肉眼可见
# 做法：把掩膜外的亮度用归一化卷积"外推"到掩膜内，再按掩膜强度把两者融合
#      L_new = (1-m)*L_out + m*L_ring，其中 L_ring 是"周围一圈的平均亮度"
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr, save_img
from route4_dcp import veil_estimate

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"


def level_match(O, mask, sigma=60.0):
    # mask∈[0,1]：需要"和周围对齐"的区域强度
    lab = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    m = np.clip(mask, 0, 1)
    w = cv2.GaussianBlur(1.0 - m, (0, 0), sigma)          # 掩膜外的权重（归一化卷积分母）
    num = cv2.GaussianBlur(L * (1.0 - m), (0, 0), sigma)  # 分子
    ring = num / (w + 1e-6)                               # 周围亮度外推到每个像素
    lab[:, :, 0] = np.clip((1 - m) * L + m * ring, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def luma_offset(O, I, s=1.0):
    a = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32)
    a[:, :, 0] = np.clip(a[:, :, 0] + (np.median(b[:, :, 0]) - np.median(a[:, :, 0])) * s, 0, 255)
    return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_LAB2BGR)


rows = []
for nm, crop in [("val_0062.jpg", (64, 736)), ("val_0064.jpg", (736, 736))]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_estimate(I, 15, 5.0, 8.0)
    O = np.clip(I.astype(np.float32) - 0.4 * V[:, :, None], 0, 255).astype(np.uint8)
    O = luma_offset(O, I, 1.0)
    mask = np.clip(V / (np.percentile(V, 99) + 1e-6), 0, 1)
    mask = cv2.GaussianBlur(mask, (0, 0), 10)
    O2 = level_match(O, mask, 60.0)
    y, x = crop
    S = 256
    small = []
    for q, t in [(I, "input %.1f" % calc_psnr(I, T)), (O, "去面纱 %.1f" % calc_psnr(O, T)),
                 (O2, "+接缝消除 %.1f" % calc_psnr(O2, T)), (T, "GT")]:
        q = q[y:y + S, x:x + S].copy()
        cv2.putText(q, t, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(q)
    rows.append(np.hstack(small))
save_img(os.path.join(OUT, "seam_levelmatch.png"), np.vstack(rows))
print("saved", flush=True)
