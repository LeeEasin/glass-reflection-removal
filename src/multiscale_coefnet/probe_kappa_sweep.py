# 探针46：把"去反射力度"直接摊开给眼睛看
# 对强反光图按 α=0/0.2/0.4/0.6/0.8/1.0 逐档去面纱，每格标 κ（反射残余）与 PSNR
# 目的：肉眼找到"反射确实没了、画面还没坏"的那个点，看它和 PSNR 最优是否一致
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr
from route4_dcp import veil_estimate

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\kappa_sweep.txt"
logf = open(LOG, "w", encoding="utf-8")

cases = ["val_0064.jpg", "val_0062.jpg", "val_0158.jpg"]
alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
rows = []
for nm in cases:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_estimate(I, 15, 5.0, 8.0)
    D = I.astype(np.float32) - T.astype(np.float32)
    denom = float((D * D).sum()) + 1e-9
    small = []
    for al in alphas:
        O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
        d = O.astype(np.float32) - T.astype(np.float32)
        kappa = float((d * D).sum()) / denom
        p = calc_psnr(O, T)
        line = "%s α=%.1f κ=%.2f PSNR=%.2f" % (nm, al, kappa, p)
        print(line, flush=True)
        logf.write(line + "\n")
        q = cv2.resize(O, (300, 168))
        cv2.putText(q, "a=%.1f k=%.2f %.1f" % (al, kappa, p), (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(q)
    gt = cv2.resize(T, (300, 168))
    cv2.putText(gt, "GT", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    small.append(gt)
    row = np.hstack(small)
    cv2.putText(row, nm, (8, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    rows.append(row)
save_img(os.path.join(OUT, "kappa_sweep.png"), np.vstack(rows))
print("SAVED", os.path.join(OUT, "kappa_sweep.png"), flush=True)
logf.close()
