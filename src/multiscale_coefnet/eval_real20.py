# Real20 评测：用 RAGNet 仓库自带的 Real20（20 对真实反光图）做"与文献同台"对比
# 目的：回答"是不是传统方法在这个问题上无效"
#   如果我们的路线1/路线2 落在文献传统方法区间（18~23dB），说明实现没跑偏，
#   之前 OpenRR-5k 上不涨分是数据集口径 + 强面纱机制问题，不是"传统方法全错"。
# 对照组（文献在 Real20 上公布的值）：
#   CEILNet 18.87 / IBCLN 19.26 / ERRNet 22.35 / RAGNet 22.95
import os
import sys
import time

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr, calc_ssim
from relsmo import relsmo
from pipeline_entry import process

BL = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\blended"
GT = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
LOG = os.path.join(OUT, "real20_eval.txt")
os.makedirs(OUT, exist_ok=True)
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def affine(L1, I):
    # 逐通道平移+缩放对齐到输入的均值方差（路线2 审计补的亮度补偿，探针38）
    Lf = L1.astype(np.float64)
    out = Lf.copy()
    for ch in range(3):
        mi, si = I[:, :, ch].mean(), I[:, :, ch].std() + 1e-6
        ml, sl = Lf[:, :, ch].mean(), Lf[:, :, ch].std() + 1e-6
        out[:, :, ch] = (Lf[:, :, ch] - ml) * (si / sl) + mi
    return np.clip(out, 0, 255).astype(np.uint8)


names = sorted(os.listdir(BL))
log("Real20 共 %d 对" % len(names))
rows = {"in": [], "r1": [], "r2": [], "r2a": []}
srows = {"in": [], "r1": [], "r2": [], "r2a": []}
for nm in names:
    t0 = time.time()
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    if I.shape != T.shape:                      # 个别图真值尺寸可能差 1 像素
        T = cv2.resize(T, (I.shape[1], I.shape[0]))
    R1 = process(I, 0.0)["restored"]            # 交付默认（路线1 + NN-C 路由）
    L1, _ = relsmo(I, 50.0, 0.05)               # 路线2 官方默认参数
    R2a = affine(L1, I)
    v = [calc_psnr(I, T), calc_psnr(R1, T), calc_psnr(L1, T), calc_psnr(R2a, T)]
    s = [calc_ssim(I, T), calc_ssim(R1, T), calc_ssim(L1, T), calc_ssim(R2a, T)]
    for k, x in zip(rows, v):
        rows[k].append(x)
    for k, x in zip(srows, s):
        srows[k].append(x)
    log("%s %dx%d 输入 %.2f/%.4f 路线1 %.2f/%.4f 路线2raw %.2f/%.4f 路线2补偿 %.2f/%.4f (%.0fs)"
        % (nm, I.shape[1], I.shape[0], v[0], s[0], v[1], s[1], v[2], s[2], v[3], s[3], time.time() - t0))

log("")
for tag, k in [("输入", "in"), ("路线1(交付)", "r1"), ("路线2(官方默认,raw)", "r2"), ("路线2(亮度补偿)", "r2a")]:
    log(">>> Real20 平均 %-18s PSNR=%.2f  SSIM=%.4f" % (tag, np.mean(rows[k]), np.mean(srows[k])))
log("")
log("文献公布值（Real20）: CEILNet 18.87 / IBCLN 19.26 / ERRNet 22.35 / RAGNet 22.95")

# 存 3 组可视化：输入 | 路线1 | 路线2补偿 | 真值
panels_rows = []
for nm in ["3.jpg", "22.jpg", "46.jpg"]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    if I.shape != T.shape:
        T = cv2.resize(T, (I.shape[1], I.shape[0]))
    R1 = process(I, 0.0)["restored"]
    L1, _ = relsmo(I, 50.0, 0.05)
    R2a = affine(L1, I)
    small = []
    for q, lb in zip([I, R1, R2a, T],
                     ["input %.1f" % calc_psnr(I, T), "route1 %.1f" % calc_psnr(R1, T),
                      "route2(comp) %.1f" % calc_psnr(R2a, T), "GT"]):
        q = cv2.resize(q, (372, 209))
        cv2.putText(q, lb, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        small.append(q)
    panels_rows.append(np.hstack(small))
save_img(os.path.join(OUT, "real20_compare.png"), np.vstack(panels_rows))
log("SAVED " + os.path.join(OUT, "real20_compare.png"))
logf.close()
print("REAL20 DONE", flush=True)
