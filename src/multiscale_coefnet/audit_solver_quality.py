# 审计1b：官方 Adam 解 vs 我的 FFT 解，在真实数据上谁更好？
# 背景：两者仅一致到 22dB（平均差15.6灰阶），说明我的 FFT 解求解的是"更强"的问题
# 在 val_0064(强) 与 val_0001(弱) 的 256x256 裁剪上，对真值算 PSNR
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
from tools import read_img, calc_psnr
from stage1_jizhun import laplacian_l0

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"

for nm, (y, x) in [("val_0064.jpg", (200, 400)), ("val_0001.jpg", (300, 500))]:
    I = read_img(BL + "\\" + nm)[y:y + 256, x:x + 256]
    T = read_img(GT + "\\" + nm)[y:y + 256, x:x + 256]
    print("\n== %s 裁剪 %dx%d ==" % (nm, I.shape[1], I.shape[0]), flush=True)
    print("输入 PSNR=%.2f" % calc_psnr(I, T), flush=True)
    for lam in [0.002, 0.001]:
        for eps in [0.0, 0.1]:
            a, _ = laplacian_l0(I, lam, eps_pix=eps, solver="fft")
            print("  λ=%.3f eps=%.1f | FFT=%.2f" % (lam, eps, calc_psnr(a, T)), flush=True)
        b, _ = laplacian_l0(I, lam, eps_pix=0.0, solver="adam")
        print("  λ=%.3f eps=-- | Adam(官方)=%.2f" % (lam, calc_psnr(b, T)), flush=True)
print("AUDIT1B DONE", flush=True)
