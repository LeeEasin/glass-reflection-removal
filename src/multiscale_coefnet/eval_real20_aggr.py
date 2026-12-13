# Real20 补充：路线1 激进档（strength=1.0，全局强平滑、无门控无修复）
# 目的：检验"传统方法愿意大幅修改时，能逼近文献值多少"——即这一族机制的天花板
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
from tools import read_img, calc_psnr, calc_ssim
from pipeline_entry import process

BL = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\blended"
GT = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\real20_aggressive.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


ps, ss = [], []
for nm in sorted(os.listdir(BL)):
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    import cv2
    if I.shape != T.shape:
        T = cv2.resize(T, (I.shape[1], I.shape[0]))
    R = process(I, 1.0)["restored"]
    p, s = calc_psnr(R, T), calc_ssim(R, T)
    ps.append(p)
    ss.append(s)
    log("%s 激进档 %.2f / %.4f（输入 %.2f）" % (nm, p, s, calc_psnr(I, T)))
log(">>> Real20 路线1 激进档 平均 PSNR=%.2f SSIM=%.4f" % (np.mean(ps), np.mean(ss)))
log("   对照：输入 18.76 / 保守档 18.91 / CEILNet 18.87 / ERRNet 22.35 / RAGNet 22.95")
logf.close()
