# 路线对比总图（审计修正后）：输入 | 路线1(交付) | 路线2(亮度补偿后) | 路线3(oracle) | 真值
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr
from relsmo import relsmo
from assign_sep import assign_separate, oracle_p
from pipeline_entry import process

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\最终对比"
os.makedirs(OUT, exist_ok=True)


def affine(L1, I):
    Lf = L1.astype(np.float64)
    out = Lf.copy()
    for ch in range(3):
        mi, si = I[:, :, ch].mean(), I[:, :, ch].std() + 1e-6
        ml, sl = Lf[:, :, ch].mean(), Lf[:, :, ch].std() + 1e-6
        out[:, :, ch] = (Lf[:, :, ch] - ml) * (si / sl) + mi
    return np.clip(out, 0, 255).astype(np.uint8)


cases = [("val_0001.jpg", "弱反光·天空鬼影"), ("val_0006.jpg", "弱反光·室内"),
         ("val_0064.jpg", "强反光·面纱斜带"), ("val_0158.jpg", "强反光·树冠面纱")]
rows = []
for nm, desc in cases:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    R1 = process(I, 0.0)["restored"]
    L1, _ = relsmo(I, 50.0, 0.05)
    R2 = affine(L1, I)
    R3, _ = assign_separate(I, oracle_p(I, T))
    panels = [I, R1, R2, R3, T]
    labels = ["input %.1f" % calc_psnr(I, T), "route1 %.1f" % calc_psnr(R1, T),
              "route2 %.1f" % calc_psnr(R2, T), "route3(oracle) %.1f" % calc_psnr(R3, T), "GT"]
    small = []
    for q, lb in zip(panels, labels):
        q = cv2.resize(q, (372, 209))
        cv2.putText(q, lb, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        small.append(q)
    stripe = np.hstack(small)
    cv2.putText(stripe, desc, (8, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    rows.append(stripe)
    print(nm, desc, "|", "  ".join(labels), flush=True)
save_img(os.path.join(OUT, "routes_compare_audited.png"), np.vstack(rows))
print("SAVED", flush=True)
