# 探针47：去面纱剂量 α 与亮度复原强度 s 的联合扫描（强6/弱6）
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr
from route4_dcp import veil_estimate
from pixel_restore import restore_luma

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\luma_sweep.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]
weak = names[:6]

alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
strengths = [0.0, 0.5, 0.7, 0.85, 1.0]
for tag, sub in [("强6", strong), ("弱6", weak)]:
    log("========== %s ==========" % tag)
    log("%-8s %s" % ("α\\s", "  ".join("%6.2f" % s for s in strengths)))
    cache = {}
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        cache[nm] = (I, T, veil_estimate(I, 15, 5.0, 8.0))
    for al in alphas:
        row = []
        for s in strengths:
            ps = []
            for nm in sub:
                I, T, V = cache[nm]
                O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
                if s > 0:
                    O = restore_luma(O, I, s)
                ps.append(calc_psnr(O, T))
            row.append(np.mean(ps))
        log("%-8.1f %s" % (al, "  ".join("%6.2f" % v for v in row)))
logf.close()
