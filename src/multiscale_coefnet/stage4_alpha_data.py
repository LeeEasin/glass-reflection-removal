# 阶段4a：为路线4 的"剂量回归器"准备数据（训练集 2000 张，半分辨率）
# 标签 α* = 让 PSNR 最高的剂量（需要真值，只在训练集上算，测试时不用）
# 特征 = 只用输入图算出的 9 个全局统计量（测试时可得）
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr
from route4_dcp import veil_estimate

TR = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计\alpha_train.npz"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\alpha_train_log.txt"
N = 2000
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def features(I, V):
    If = I.astype(np.float32)
    gray = If.mean(axis=2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    hsv = cv2.cvtColor(I, cv2.COLOR_BGR2HSV).astype(np.float32)
    return [float(V.mean()), float(V.std()), float(np.percentile(V, 90)),
            float(gray.mean()), float(gray.std()), float(np.mean(np.abs(gx) + np.abs(gy))),
            float(hsv[:, :, 1].mean() / 255.0), float(hsv[:, :, 2].mean() / 255.0),
            float(V.mean() / (gray.mean() + 1e-6))]


names = sorted(os.listdir(TR))
rng = np.random.RandomState(0)
if len(names) > N:
    idx = rng.choice(len(names), N, replace=False)
    names = [names[i] for i in sorted(idx)]

X, Y = [], []
for i, nm in enumerate(names):
    I = read_img(os.path.join(TR, nm))
    T = read_img(os.path.join(TG, nm))
    # 半分辨率：加快标签搜索，且对全局统计影响很小
    I = cv2.resize(I, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    T = cv2.resize(T, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_AREA)
    V = veil_estimate(I, 15, 5.0, 8.0)
    best = (-99, 0.0)
    for al in np.arange(0.0, 1.01, 0.1):
        R = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
        p = calc_psnr(R, T)
        if p > best[0]:
            best = (p, float(al))
    X.append(features(I, V))
    Y.append(best[1])
    if (i + 1) % 200 == 0:
        log("已处理 %d/%d" % (i + 1, len(names)))

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)
np.savez(OUT, X=X, Y=Y)
log("DONE X=%s Y均值=%.3f α=0占比=%.0f%%" % (str(X.shape), Y.mean(), 100 * (Y == 0).mean()))
logf.close()
