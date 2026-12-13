# 探针3：存在性门用 e0 还是 e2、阈值多少——既要保住 PSNR 又要真的擦掉弱鬼影
import os
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr, calc_ssim
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\阶段1_3"
names = sorted(os.listdir(BL))[:6]
imgs = [(read_img(os.path.join(BL, n)), read_img(os.path.join(GT, n))) for n in names]

configs = [("e0_0.15", 0.15, False), ("e2_0.10", 0.10, True),
           ("e2_0.05", 0.05, True), ("e2_0.15", 0.15, True)]
for tag, div, ue2 in configs:
    ps, ss = [], []
    for I, T in imgs:
        M = make_M(I, pres_div=div, use_e2=ue2)
        s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.01, gate=0.05)
        s3 = xiufu(s2, M)
        ps.append(calc_psnr(s3, T))
        ss.append(calc_ssim(s3, T))
    # val_0001 的四联图看鬼影
    I, T = imgs[0]
    M = make_M(I, pres_div=div, use_e2=ue2)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.01, gate=0.05)
    s3 = xiufu(s2, M)
    panels = [I, s2, s3, T]
    tags = ["input", "stage2", "stage3", "gt"]
    small = []
    for pnm, tg in zip(panels, tags):
        q = cv2.resize(pnm, (384, 216))
        cv2.putText(q, tg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        small.append(q)
    save_img(os.path.join(OUT, "probe3_%s_val0001.jpg" % tag), np.hstack(small))
    print("%s\t平均PSNR=%.2f\t平均SSIM=%.4f" % (tag, np.mean(ps), np.mean(ss)))
print("PROBE3 DONE")
