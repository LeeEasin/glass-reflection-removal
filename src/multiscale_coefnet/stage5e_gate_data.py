# 阶段5e：去面纱"开关"的数据准备
# 关键改变：不再回归"剂量大小"，而是直接学"这张图做去雾式去面纱会不会变好"
# 标签来自训练对：ΔPSNR = PSNR(dehaze(I), T) − PSNR(I, T) > 0 记 1
# 这样网络学的是"该不该动手"，正好是自动模式唯一缺的那个判断
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr
from pipeline_v3 import dehaze

TR = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
OLD = r"D:\数字图像处理大作业\反射去除\结果\审计\dose_cache.npz"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计\gate_cache.npz"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\gate_data.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


# 必须和 stage5d 用同样的抽样顺序，才能复用已缓存好的 160×160 图片
names = sorted(os.listdir(TR))
np.random.RandomState(0).shuffle(names)
d = np.load(OLD)
N = len(d["Y"])
names = names[:N]
log("复用缓存图片 %d 张，开始算 ΔPSNR 标签" % N)
X = d["X"]
Y = np.zeros(N, np.float32)
DET = np.zeros(N, np.float32)
for i, nm in enumerate(names):
    I = read_img(os.path.join(TR, nm))
    T = read_img(os.path.join(TG, nm))
    I = cv2.resize(I, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    T = cv2.resize(T, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_AREA)
    J, _ = dehaze(I)
    det = calc_psnr(J, T) - calc_psnr(I, T)
    DET[i] = det
    Y[i] = 1.0 if det > 0.2 else 0.0
    if (i + 1) % 500 == 0:
        log("已处理 %d/%d，当前正样本占比 %.0f%%" % (i + 1, N, 100 * Y[:i + 1].mean()))
np.savez_compressed(OUT, X=X, Y=Y, DET=DET)
log("完成：正样本 %.0f%%，ΔPSNR 均值 %.2f 中位 %.2f"
    % (100 * Y.mean(), DET.mean(), np.median(DET)))
logf.close()
