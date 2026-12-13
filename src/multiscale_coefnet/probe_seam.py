# 探针58：只看"好不好看"——V̂ 的平滑尺度对残留接缝的影响（100% 裁剪对比）
# 固定"平均减掉的灰阶量"一致，只改 V̂ 的平滑程度，看反射区边界是否明显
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


def luma_offset(O, I, strength=1.0):
    lo = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    li = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32)
    off = (np.median(li[:, :, 0]) - np.median(lo[:, :, 0])) * strength
    lo[:, :, 0] = np.clip(lo[:, :, 0] + off, 0, 255)
    return cv2.cvtColor(lo.astype(np.uint8), cv2.COLOR_LAB2BGR)


rows = []
for nm, crop in [("val_0062.jpg", (64, 736)), ("val_0064.jpg", (736, 736))]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    y, x = crop
    S = 256
    small = []
    base = veil_estimate(I, 15, 5.0, 8.0)
    tgt = 12.0                       # 目标：平均减掉 12 灰阶（各档统一）
    for sg in (8.0, 24.0, 48.0):
        V = veil_estimate(I, 15, 5.0, sg) if sg > 8 else base
        al = tgt / (V.mean() + 1e-6)
        O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
        O = luma_offset(O, I, 1.0)
        q = O[y:y + S, x:x + S]
        q = q.copy()
        cv2.putText(q, "sigma=%.0f a=%.2f %.1f" % (sg, al, calc_psnr(O, T)),
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(q)
    q = I[y:y + S, x:x + S].copy()
    cv2.putText(q, "input", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    small.insert(0, q)
    q = T[y:y + S, x:x + S].copy()
    cv2.putText(q, "GT", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    small.append(q)
    rows.append(np.hstack(small))
save_img(os.path.join(OUT, "seam_vs_sigma.png"), np.vstack(rows))
print("SAVED", os.path.join(OUT, "seam_vs_sigma.png"), flush=True)
