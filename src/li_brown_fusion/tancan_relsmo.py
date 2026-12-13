# 路线2 参数扫描：lambda（拉普拉斯保真权重）x thr（弱梯度阈值参数）
# 目标：弱子集不掉分（>=输入-0.3）、强子集保住 val_0064 的正增益
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
from tools import read_img, calc_psnr
from relsmo import relsmo

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
names = sorted(os.listdir(BL))
energy = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float64)
    T = read_img(os.path.join(GT, nm)).astype(np.float64)
    energy.append((np.abs(I - T).mean(), nm))
energy.sort(reverse=True)
strong = [nm for _, nm in energy[:6]]
weak = names[:6]

imgs = {}
for nm in weak + strong:
    imgs[nm] = (read_img(os.path.join(BL, nm)), read_img(os.path.join(GT, nm)))

print("lam\tthr\tweak平均\tstrong平均\tval0064\tval0001")
for lam in [50, 200, 800]:
    for thr in [0.01, 0.02, 0.05]:
        pw, ps = [], []
        for nm in weak:
            I, T = imgs[nm]
            L1, _ = relsmo(I, lam=lam, thr=thr)
            pw.append(calc_psnr(L1, T))
        for nm in strong:
            I, T = imgs[nm]
            L1, _ = relsmo(I, lam=lam, thr=thr)
            ps.append(calc_psnr(L1, T))
        print("%d\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f" %
              (lam, thr, np.mean(pw), np.mean(ps), ps[0], pw[0]), flush=True)
print("SCAN DONE")
