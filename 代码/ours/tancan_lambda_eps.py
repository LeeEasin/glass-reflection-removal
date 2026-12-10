# 参数探查：lambda 和 像素保真权重 eps_pix 的网格，看哪个组合不再"擦过头"
# 背景：验证集反光偏弱（输入PSNR就有33），精确FFT解+纯拉普拉斯保真会把平坦区色调擦漂
import os
import numpy as np
from tools import read_img, calc_psnr, calc_ssim
from stage1_jizhun import laplacian_l0

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
names = sorted(os.listdir(BL))[:3]

print("lam\teps\t平均PSNR\t平均SSIM")
for lam in [0.0005, 0.001, 0.002]:
    for eps in [0.0, 0.02, 0.1, 0.5]:
        ps, ss = [], []
        for nm in names:
            I = read_img(os.path.join(BL, nm))
            T = read_img(os.path.join(GT, nm))
            out, _ = laplacian_l0(I, lam, eps_pix=eps)
            ps.append(calc_psnr(out, T))
            ss.append(calc_ssim(out, T))
        print("%.4f\t%.2f\t%.2f\t%.4f" % (lam, eps, np.mean(ps), np.mean(ss)))
print("PROBE DONE")
