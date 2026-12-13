# 跑反射去除部分（阶段1-3）的小实验：拿前几张验证图看效果、记指标
# 用法：conda run -n picture_process python pao_fanshe_shiyan.py
import os
import csv
import time
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr, calc_ssim
from stage1_jizhun import laplacian_l0
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu

# ------- 实验设置 -------
N = 6                 # 先跑6张看效果，全量300张以后再说
LAM = 0.001           # 探针1选的值
EPS_PIX = 0.1         # 像素保真权重，压平坦区色调漂移（探针1）
BETA_M = 1.0          # 自适应强度（探针2）
GATE = 0.05           # 无反光区底噪力气（探针2）
BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\阶段1_3"
os.makedirs(OUT, exist_ok=True)

names = sorted(os.listdir(BL))[:N]

# 阶段0 的 sanity：恒等映射应该满分
dummy = read_img(os.path.join(BL, names[0]))
print("sanity 恒等映射 PSNR =", calc_psnr(dummy, dummy))

rows = []
for i, nm in enumerate(names):
    t0 = time.time()
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))

    s1, n1 = laplacian_l0(I, LAM, eps_pix=EPS_PIX)                  # 阶段1：全局力气
    M = make_M(I)                                      # 反光地图
    s2, n2 = laplacian_l0_zishiying(I, LAM, M, BETA_M, eps_pix=EPS_PIX, gate=GATE)  # 阶段2：按地图出力
    s3 = xiufu(s2, M)                                  # 阶段3：修复

    rows.append([nm,
                 round(calc_psnr(I, T), 2), round(calc_ssim(I, T), 4),
                 round(calc_psnr(s1, T), 2), round(calc_ssim(s1, T), 4),
                 round(calc_psnr(s2, T), 2), round(calc_ssim(s2, T), 4),
                 round(calc_psnr(s3, T), 2), round(calc_ssim(s3, T), 4),
                 round(time.time() - t0, 1)])
    print(nm, "输入/阶段1/阶段2/阶段3 PSNR =",
          rows[-1][1], rows[-1][3], rows[-1][5], rows[-1][7], "| 耗时", rows[-1][9], "s")

    # 前3张存五联对比图：输入|阶段1|阶段2|阶段3|真值
    if i < 3:
        panels = [I, s1, s2, s3, T]
        tags = ["input", "stage1", "stage2", "stage3", "gt"]
        small = []
        for pnm, tag in zip(panels, tags):
            q = cv2.resize(pnm, (384, 216))
            cv2.putText(q, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            small.append(q)
        save_img(os.path.join(OUT, "duibi_%s" % nm), np.hstack(small))
        save_img(os.path.join(OUT, "M_%s" % nm), (M * 255).astype(np.uint8))

# 指标存 csv
with open(os.path.join(OUT, "zhibiao.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["name", "in_psnr", "in_ssim", "s1_psnr", "s1_ssim",
                "s2_psnr", "s2_ssim", "s3_psnr", "s3_ssim", "sec"])
    w.writerows(rows)

# 平均值
a = np.array([[r[1], r[3], r[5], r[7]] for r in rows], np.float64)
print("平均 PSNR  输入=%.2f 阶段1=%.2f 阶段2=%.2f 阶段3=%.2f" % tuple(a.mean(axis=0)))
a2 = np.array([[r[2], r[4], r[6], r[8]] for r in rows], np.float64)
print("平均 SSIM  输入=%.4f 阶段1=%.4f 阶段2=%.4f 阶段3=%.4f" % tuple(a2.mean(axis=0)))
print("ALL DONE")
