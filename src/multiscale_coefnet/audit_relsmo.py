# 审计3：路线2 相对平滑度移植保真度
# ① 归一化迭代上限 80（我的改动）vs 500（官方）结果差异
# ② 用官方 demo 自带图 reflection_in.jpg 跑，看行为是否与官方 demo 一致
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
import numpy as np
from tools import read_img, save_img, calc_psnr
from relsmo import relsmo

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
import os
os.makedirs(OUT, exist_ok=True)

for nm in ["val_0064.jpg", "val_0001.jpg"]:
    I = read_img(BL + "\\" + nm)
    a, _ = relsmo(I, 50.0, 0.05, max_norm_it=80)
    b, _ = relsmo(I, 50.0, 0.05, max_norm_it=500)
    print("%s  上限80 vs 上限500 PSNR=%.2f dB，最大差=%d" %
          (nm, calc_psnr(a, b), np.abs(a.astype(int) - b.astype(int)).max()), flush=True)

# 官方 demo 图（自带输入，官方 demo 里用 lambda=50 得到 background/reflection）
p = r"D:\数字图像处理大作业\反射去除\src\未交付\li_cvpr14_layer\reflection_in.jpg"
D = read_img(p)
print("官方demo图尺寸:", D.shape, flush=True)
L1, L2 = relsmo(D, 50.0, 0.05)
save_img(OUT + r"\official_demo_L1_background.png", L1)
save_img(OUT + r"\official_demo_L2_reflection.png", L2)
# 与官方 demo.m 一致：显示时 LB*2 提亮；这里检查 L1*2 与输入的关系
print("L1 均值=%.1f 输入均值=%.1f（官方 demo 显示 LB*2，说明 L1 偏暗属预期）" %
      (L1.mean(), D.mean()), flush=True)
print("AUDIT3 DONE", flush=True)
