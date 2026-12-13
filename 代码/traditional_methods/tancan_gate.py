# 探针2：门控形式 lambda(M)=lam*(gate+beta*M) 的 gate/beta 网格
import os
import numpy as np
from tools import read_img, calc_psnr, calc_ssim
from stage2_zishiying import make_M, laplacian_l0_zishiying

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
names = sorted(os.listdir(BL))[:6]

imgs = [(read_img(os.path.join(BL, n)), read_img(os.path.join(GT, n))) for n in names]
pin = np.mean([calc_psnr(I, T) for I, T in imgs])
print("输入平均PSNR = %.2f" % pin)

print("gate\tbeta\t平均PSNR\t平均SSIM\tval1_PSNR")
for gate in [0.05, 0.1, 0.2]:
    for beta in [1.0, 3.0]:
        ps, ss = [], []
        for I, T in imgs:
            M = make_M(I)
            out, _ = laplacian_l0_zishiying(I, 0.001, M, beta_m=beta, gate=gate, eps_pix=0.1)
            ps.append(calc_psnr(out, T))
            ss.append(calc_ssim(out, T))
        M1 = make_M(imgs[0][0])
        o1, _ = laplacian_l0_zishiying(imgs[0][0], 0.001, M1, beta_m=beta, gate=gate, eps_pix=0.1)
        print("%.2f\t%.1f\t%.2f\t%.4f\t%.2f" % (gate, beta, np.mean(ps), np.mean(ss), calc_psnr(o1, imgs[0][1])))
print("PROBE2 DONE")
