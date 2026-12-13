# 探针54：放大看"反射区和其他地方不一致"到底长什么样（100% 原尺寸裁剪）
# 在 V̂ 最大的位置裁 256×256，输出：输入 / v2输出 / 真值 / 残差(放大4倍)
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr
from pipeline_v2 import restore_v2
from route4_dcp import veil_estimate

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"

rows = []
for nm in ["val_0062.jpg", "val_0064.jpg"]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_estimate(I, 15, 5.0, 8.0)
    o = restore_v2(I, None, True)
    O = o["restored"]
    # 找 V̂ 最大的窗口
    h, w = V.shape
    S = 256
    best, pos = -1, (0, 0)
    for y in range(0, max(1, h - S), 32):
        for x in range(0, max(1, w - S), 32):
            s = float(V[y:y + S, x:x + S].mean())
            if s > best:
                best, pos = s, (y, x)
    y, x = pos
    ci = I[y:y + S, x:x + S]
    co = O[y:y + S, x:x + S]
    ct = T[y:y + S, x:x + S]
    # 残差：输出与真值差 4 倍放大 + 128 偏移
    diff = np.clip((co.astype(np.float32) - ct.astype(np.float32)) * 4 + 128, 0, 255).astype(np.uint8)
    panels = [ci, co, ct, diff]
    tags = ["input", "v2", "GT", "|out-GT| x4"]
    small = []
    for q, tg in zip(panels, tags):
        q = q.copy()
        cv2.putText(q, tg, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        small.append(q)
    row = np.hstack(small)
    cv2.putText(row, "%s  crop@(%d,%d)  PSNR %.1f" % (nm, y, x, calc_psnr(O, T)),
                (8, 286), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    rows.append(row)
    print(nm, "crop", y, x, "PSNR", calc_psnr(O, T), flush=True)
save_img(os.path.join(OUT, "zoom_artifact.png"), np.vstack(rows))
print("SAVED", os.path.join(OUT, "zoom_artifact.png"), flush=True)
