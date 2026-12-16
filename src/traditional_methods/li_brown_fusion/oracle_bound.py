# 门槛实验：oracle 融合上界（零训练）
# T_oracle = 逐像素取 |L1-T| 与 |R1-T| 中更小者 —— 融合类方法的理论上限
# 若上界相对路线1没肉，NN 融合门不值得训
# ----------------------------------------------------------------------------
# oracle 融合上界：已知真值 T 时，逐像素在 L1（路线2）与 R1（路线1）中
# 选误差更小的那个：pick = |L1-T| < |R1-T|，O = where(pick, L1, R1)。
# 用途：判断“把两条路线融合”理论上还能比路线1好多少——若上界没有明显
# 提升，则训练 NN 融合门没有意义（报告 6.16 的门槛实验）。
# 配置：LAM=800、THR=0.02（与 fuse_routes 一致）；weak/strong 各 6 张。
# 输出：逐张打印路线1 / oracle 融合 PSNR 与“选 L2 的比例”，最后打印子集平均。
# ----------------------------------------------------------------------------
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
from tools import read_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from relsmo import relsmo

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LAM, THR = 800.0, 0.02


# 路线1 主干：make_M → 自适应 L0(0.001, gate=0.05, eps_pix=0.1) → xiufu。
def route1(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    return xiufu(s2, M)


names = sorted(os.listdir(BL))
energy = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float64)
    T = read_img(os.path.join(GT, nm)).astype(np.float64)
    energy.append((np.abs(I - T).mean(), nm))
energy.sort(reverse=True)
subs = [("weak", names[:6]), ("strong", [nm for _, nm in energy[:6]])]
for tag, sub in subs:
    r1s, os_ = [], []
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm)).astype(np.float64)
        R1 = route1(I).astype(np.float64)
        L1, _ = relsmo(I, lam=LAM, thr=THR)
        L1 = L1.astype(np.float64)
        pick = np.abs(L1 - T) < np.abs(R1 - T)
        O = np.where(pick, L1, R1)
        r1s.append(calc_psnr(R1.astype(np.uint8), T.astype(np.uint8)))
        os_.append(calc_psnr(np.clip(O, 0, 255).astype(np.uint8), T.astype(np.uint8)))
        print("%s %s 路线1=%.2f oracle融合=%.2f (选L2比例=%.2f)" %
              (tag, nm, r1s[-1], os_[-1], pick.mean()), flush=True)
    print("%s 平均 路线1=%.2f oracle融合=%.2f" % (tag, np.mean(r1s), np.mean(os_)), flush=True)
print("ORACLE BOUND DONE", flush=True)
