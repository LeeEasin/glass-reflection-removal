# 路线3 机制检验（合成受控）：反射类型/强度已知，比较三种机制
#   路线1 抑制(l0) / 路线2 相对平滑度 / 路线3 梯度分配(oracle p) / 路线3 手工 p
# 预期：梯度型反射(硬边缘鬼影)上，分配机制应显著优于抑制机制
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr
from stage1_jizhun import laplacian_l0
from stage2_zishiying import make_M
from relsmo import relsmo
from assign_sep import assign_separate, oracle_p

TRB = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TRG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线3"
os.makedirs(OUT, exist_ok=True)
names = sorted(os.listdir(TRG))[:3]


def synth(T_u8, R_u8, w_ref, sigma):
    # 探针35：改为加性模型 I = T + α·blur(R)（Levin-Weiss / ERRNet 的合成方式）
    # 原凸组合 I=(1-w)T+wR 与分配法的能量推导 (∇I=∇T+∇R) 不匹配，会冤枉该机制
    T = T_u8.astype(np.float64)
    R = cv2.GaussianBlur(R_u8.astype(np.float64), (0, 0), sigma)
    return np.clip(T + w_ref * R, 0, 255).astype(np.uint8)


print("图 | w sigma | 输入 | r1保守 | r1激进 | r2 | r3oracle | r3手工p", flush=True)
rows = []
for k, nm in enumerate(names):
    T = read_img(os.path.join(TRG, nm))
    R = cv2.resize(read_img(os.path.join(TRB, names[(k + 1) % 3])), (T.shape[1], T.shape[0]))
    for w_ref in [0.15, 0.3]:
        for sigma in [2, 4]:
            I = synth(T, R, w_ref, sigma)
            m1, _ = laplacian_l0(I, 0.001, eps_pix=0.1)
            m2, _ = laplacian_l0(I, 0.002, eps_pix=0.0)
            m3, _ = relsmo(I, 50.0, 0.05)
            po = oracle_p(I, T)
            m4, _ = assign_separate(I, po)
            ph = make_M(I)
            m5, _ = assign_separate(I, ph)
            vals = [calc_psnr(I, T), calc_psnr(m1, T), calc_psnr(m2, T),
                    calc_psnr(m3, T), calc_psnr(m4, T), calc_psnr(m5, T)]
            rows.append(vals)
            print("%s | %.2f %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f" %
                  (nm[:11], w_ref, sigma, *vals), flush=True)
            if k == 0 and w_ref == 0.3 and sigma == 2:
                panels = [I, m4, m5, T]
                tags = ["input", "r3_oracle", "r3_hand", "gt"]
                small = []
                for q, tg in zip(panels, tags):
                    q = cv2.resize(q, (420, 236))
                    cv2.putText(q, tg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                    small.append(q)
                save_img(os.path.join(OUT, "synth_r3_%s.png" % nm), np.hstack(small))
                save_img(os.path.join(OUT, "synth_p_oracle_%s.png" % nm), (po * 255).astype(np.uint8))
                save_img(os.path.join(OUT, "synth_p_hand_%s.png" % nm), (ph * 255).astype(np.uint8))
a = np.array(rows)
g = a - a[:, :1]
print("平均 PSNR: 输入%.2f r1保守%.2f r1激进%.2f r2%.2f r3oracle%.2f r3手工%.2f" %
      tuple(a.mean(axis=0)), flush=True)
print("平均增益: r1保守%+.2f r1激进%+.2f r2%+.2f r3oracle%+.2f r3手工%+.2f" %
      tuple(g.mean(axis=0)[1:]), flush=True)
print("SYNTH R3 DONE", flush=True)
