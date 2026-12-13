# 路线4 在 val_300 全量上的逐图增益分布（只跑路线4，快）
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
from tools import read_img, calc_psnr
from route4_dcp import dcp_remove_learned

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\route4_delta.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


rows = []
for nm in sorted(os.listdir(BL)):
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    R, V, al = dcp_remove_learned(I)
    d = calc_psnr(R, T) - calc_psnr(I, T)
    rows.append((d, nm, al))

d = np.array([r[0] for r in rows])
log("val_300 路线4 逐图 ΔPSNR：均值 %.2f 中位 %.2f  改善(>0.1) %d 张  变差(<-0.1) %d 张  几乎不动 %d 张"
    % (d.mean(), np.median(d), int((d > 0.1).sum()), int((d < -0.1).sum()),
       int((np.abs(d) <= 0.1).sum())))
rows.sort(reverse=True)
log("增益前5:")
for dd, nm, al in rows[:5]:
    log("  %-13s %+.2f (α=%.2f)" % (nm, dd, al))
log("损失前5:")
for dd, nm, al in rows[-5:]:
    log("  %-13s %+.2f (α=%.2f)" % (nm, dd, al))
# 只统计被触发（α>0）的图
act = [r for r in rows if r[2] > 0]
log("被触发 %d 张（占 %.0f%%），其中平均 ΔPSNR %+.2f"
    % (len(act), 100 * len(act) / len(rows), np.mean([r[0] for r in act]) if act else 0.0))
logf.close()
