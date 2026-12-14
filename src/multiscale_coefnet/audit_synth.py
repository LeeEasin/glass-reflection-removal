# 审计2：合成反射受控实验（文献原论文的验证方式）
# 成像模型（CVPR17 式2 / Li&Brown）：I = W*T + (1-W)*(k*R)
#   T = 数据集干净背景；R = 另一张图（提供反射内容）；k = 高斯模糊（反射失焦）
# 强度扫描：反射权重 (1-W) = 0.15/0.3/0.5；模糊 sigma = 2/4
# 目的：在"模型假设成立"的数据上，路线1/路线2 到底有没有效
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
import numpy as np
import cv2
from tools import read_img, calc_psnr
from stage1_jizhun import laplacian_l0
from relsmo import relsmo

TRB = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TRG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
names = sorted(os.listdir(TRG))[:3]


def synth(T_u8, R_u8, w_ref, sigma):
    T = T_u8.astype(np.float64)
    R = cv2.GaussianBlur(R_u8.astype(np.float64), (0, 0), sigma)
    I = (1 - w_ref) * T + w_ref * R          # W=1-w_ref
    return np.clip(I, 0, 255).astype(np.uint8)


print("案例 | w_ref sigma | 输入 | 路线1保守 | 路线1激进 | 路线2", flush=True)
rows = []
for k, nm in enumerate(names):
    T = read_img(os.path.join(TRG, nm))
    name2 = names[(k + 1) % len(names)]
    R = read_img(os.path.join(TRB, name2))   # 用另一张含反射图当反射源
    R = cv2.resize(R, (T.shape[1], T.shape[0]))
    for w_ref in [0.15, 0.3, 0.5]:
        for sigma in [2, 4]:
            I = synth(T, R, w_ref, sigma)
            # 路线1 保守（交付配置的参数，无门控因为这是合成全图反射）
            m1, _ = laplacian_l0(I, 0.001, eps_pix=0.1)
            # 路线1 激进（论文原始：eps=0）
            m2, _ = laplacian_l0(I, 0.002, eps_pix=0.0)
            # 路线2
            m3, _ = relsmo(I, lam=50.0, thr=0.05)
            p_in = calc_psnr(I, T)
            p1, p2, p3 = calc_psnr(m1, T), calc_psnr(m2, T), calc_psnr(m3, T)
            rows.append([w_ref, sigma, p_in, p1, p2, p3])
            print("%s | %.2f %d | %.2f | %.2f | %.2f | %.2f" %
                  (nm[:11], w_ref, sigma, p_in, p1, p2, p3), flush=True)
a = np.array(rows)
print("平均 | | %.2f | %.2f | %.2f | %.2f" % tuple(a[:, 2:].mean(axis=0)), flush=True)
print("相对输入的增益：路线1保守 %+.2f / 激进 %+.2f / 路线2 %+.2f" %
      ((a[:, 3] - a[:, 2]).mean(), (a[:, 4] - a[:, 2]).mean(), (a[:, 5] - a[:, 2]).mean()), flush=True)
print("AUDIT2 DONE", flush=True)
