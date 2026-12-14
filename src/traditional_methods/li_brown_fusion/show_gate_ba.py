# NN 融合门版"去除前 vs 去除后"两联对比（用户要的图）
# 案例：弱鬼影 val_0001/val_0002 + 强面纱 val_0064/val_0158
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr
from stage_gate_test import gate_fuse

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\融合门"
os.makedirs(OUT, exist_ok=True)

rows = []
for nm in ["val_0001.jpg", "val_0002.jpg", "val_0064.jpg", "val_0158.jpg"]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    G, w = gate_fuse(I)
    p = calc_psnr(G, T)
    pin = calc_psnr(I, T)
    panels = [I, G, T]
    tags = ["before", "after(NN gate) %.1fdB" % p, "gt (input %.1fdB)" % pin]
    small = []
    for q, tg in zip(panels, tags):
        q = cv2.resize(q, (560, 315))
        cv2.putText(q, tg, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        small.append(q)
    rows.append(np.hstack(small))
    print(nm, "input=%.2f gate=%.2f" % (pin, p), flush=True)
save_img(os.path.join(OUT, "before_after_NNgate.png"), np.vstack(rows))
print("BA SAVED", flush=True)
