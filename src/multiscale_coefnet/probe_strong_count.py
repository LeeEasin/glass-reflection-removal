# 统计"强反射"到底有多少张：用 mean|I−T|（输入与真值的平均绝对差，灰阶）作为反射强度代理
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
from tools import read_img

V_BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
V_GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
T_BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
T_GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\strong_count.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def energies(bl, gt, names):
    out = []
    for nm in names:
        I = read_img(os.path.join(bl, nm)).astype(np.float32)
        T = read_img(os.path.join(gt, nm)).astype(np.float32)
        out.append((float(np.abs(I - T).mean()), nm))
    return out


vnames = sorted(os.listdir(V_BL))
ve = energies(V_BL, V_GT, vnames)
v = np.array([e for e, _ in ve])
log("===== val_300（300 张，全部统计）=====")
log("反射强度 mean|I−T|：最小 %.1f  中位 %.1f  均值 %.1f  最大 %.1f"
    % (v.min(), np.median(v), v.mean(), v.max()))
for th in (5, 10, 15, 20, 25, 30):
    log("  > %2d 灰阶：%3d 张（%.0f%%）" % (th, int((v > th).sum()), 100 * (v > th).mean()))
log("强度前 6（一直用的'强6'）：")
ve.sort(reverse=True)
for e, nm in ve[:6]:
    log("  %-13s %.1f" % (nm, e))

# 训练集抽样 1500 张
tnames = sorted(os.listdir(T_BL))
rng = np.random.RandomState(0)
pick = [tnames[i] for i in rng.choice(len(tnames), 1500, replace=False)]
te = np.array([e for e, _ in energies(T_BL, T_GT, pick)])
log("")
log("===== 训练集抽样 1500 张 =====")
log("反射强度：中位 %.1f 均值 %.1f 最大 %.1f" % (np.median(te), te.mean(), te.max()))
for th in (5, 10, 15, 20, 25, 30):
    log("  > %2d 灰阶：%3.0f%%（按比例推算全量约 %d 张）"
        % (th, 100 * (te > th).mean(), int((te > th).mean() * 5000)))
logf.close()
