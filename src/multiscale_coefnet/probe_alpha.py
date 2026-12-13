# 探针41：路线4 的"剂量"能不能从图像自身特征预测出来（决定这条路值不值得做）
# 做法：在 val_300 全量上，对每张图求"让 PSNR 最高的 α"（需要真值，只做诊断），
#       再看它与"不需要真值的图像特征"的相关性。相关性高 => 剂量可学，路线成立。
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr
from route4_dcp import veil_estimate, dark_channel

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\probe_alpha.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def features(I, V):
    # 只用 I 自身就能算出来的特征（测试时可用）
    If = I.astype(np.float32)
    gray = If.mean(axis=2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = float(np.mean(np.abs(gx) + np.abs(gy)))
    hsv = cv2.cvtColor(I, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = float(hsv[:, :, 1].mean() / 255.0)
    val = float(hsv[:, :, 2].mean() / 255.0)
    return {
        "meanV0": float(V.mean()),                 # 暗通道余量均值（反射光估计强度）
        "stdV0": float(V.std()),
        "p90V0": float(np.percentile(V, 90)),
        "meanI": float(gray.mean()),
        "stdI": float(gray.std()),
        "grad": gmag,
        "sat": sat,
        "val": val,
        "V0overI": float(V.mean() / (gray.mean() + 1e-6)),
    }


names = sorted(os.listdir(BL))
alphas, feats = [], []
for i, nm in enumerate(names):
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_estimate(I, 15, 5.0, 8.0)
    best = (-99, 0.0)
    for al in np.arange(0.0, 1.01, 0.1):
        R = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
        p = calc_psnr(R, T)
        if p > best[0]:
            best = (p, float(al))
    alphas.append(best[1])
    feats.append(features(I, V))
    if (i + 1) % 50 == 0:
        log("已处理 %d/%d" % (i + 1, len(names)))

alphas = np.array(alphas)
log("")
log("α* 分布: 均值%.2f 中位%.2f  α=0占比%.0f%%  α>=0.4占比%.0f%%"
    % (alphas.mean(), np.median(alphas), 100 * (alphas == 0).mean(), 100 * (alphas >= 0.4).mean()))
keys = list(feats[0].keys())
log("%-10s %-8s" % ("特征", "与α*相关"))
for k in keys:
    x = np.array([f[k] for f in feats])
    c = float(np.corrcoef(x, alphas)[0, 1]) if x.std() > 1e-9 else 0.0
    log("%-10s %-8.3f" % (k, c))
np.save(r"D:\数字图像处理大作业\反射去除\结果\审计\alpha_star_val.npy", alphas)
log("saved")
logf.close()
