# 探针40：暗通道能否直接估出加性反射层 V=I−T（路线4 选型前的量化检验）
# 只做"估计量 vs 真值"的相关与最优剂量 PSNR，不写完整算法
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
from tools import read_img, calc_psnr

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\probe_dcp.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def dark_channel(x, k=15):
    m = x.min(axis=2)
    return cv2.erode(m, np.ones((k, k), np.uint8))


def block_mean(x, bs=16):
    h, w = x.shape[:2]
    hh, ww = h // bs * bs, w // bs * bs
    a = x[:hh, :ww].astype(np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    return a.reshape(hh // bs, bs, ww // bs, bs).mean(axis=(1, 3)).ravel()


def local_pct(x, frac=0.1, win_div=3):
    # 大窗口低分位数（先用缩小图近似，再放大回来）
    h, w = x.shape
    s = max(1, min(h, w) // win_div)
    small = cv2.resize(x, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)
    out = np.zeros_like(small, dtype=np.float32)
    r = 1
    for i in range(small.shape[0]):
        for j in range(small.shape[1]):
            i0, i1 = max(0, i - r), min(small.shape[0], i + r + 1)
            j0, j1 = max(0, j - r), min(small.shape[1], j + r + 1)
            out[i, j] = np.percentile(small[i0:i1, j0:j1], frac * 100)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


names_all = sorted(os.listdir(BL))
en = []
for nm in names_all:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
cases = [(nm, "强") for _, nm in en[:6]] + [(nm, "弱") for nm in names_all[:6]]

log("%-13s %-4s %-8s %-8s %-8s %-8s" % ("图片", "类", "corr(A)", "corr(B)", "corr(C)", "corr(D)"))
res = {"A": [], "B": [], "C": [], "D": []}
for nm, tag in cases:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    V = I - T
    D = dark_channel(I.astype(np.uint8), 15).astype(np.float32)
    est = {
        "A": D,
        "B": np.maximum(D - local_pct(D, 0.1, 3), 0),
        "C": np.maximum(D - np.percentile(D, 5), 0),
        "D": cv2.GaussianBlur(D, (0, 0), 16),
    }
    vb = block_mean(V)
    line = "%-13s %-4s" % (nm, tag)
    for k in ["A", "B", "C", "D"]:
        eb = block_mean(est[k])
        c = float(np.corrcoef(vb, eb)[0, 1]) if eb.std() > 1e-6 else 0.0
        res[k].append(c)
        line += " %-8.3f" % c
    log(line)
log(">>> 平均相关: " + "  ".join("%s=%.3f" % (k, np.mean(v)) for k, v in res.items()))

# 最优剂量扫描：T_hat = I − α * est，看 PSNR 最高能到多少（按图各自最优 α，即上界）
log("")
log("最优剂量（每张图自己挑 α，属于上界，不是可用结果）：")
for nm, tag in cases:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    D = dark_channel(I.astype(np.uint8), 15).astype(np.float32)
    estDs = {
        "A": D,
        "B": np.maximum(D - local_pct(D, 0.1, 3), 0),
        "C": np.maximum(D - np.percentile(D, 5), 0),
    }
    p0 = calc_psnr(I.astype(np.uint8), T.astype(np.uint8))
    line = "%-13s %-4s 输入%.2f" % (nm, tag, p0)
    for k, e in estDs.items():
        best = (-99, 0)
        for al in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
            Th = np.clip(I - al * e[:, :, None], 0, 255).astype(np.uint8)
            p = calc_psnr(Th, T.astype(np.uint8))
            if p > best[0]:
                best = (p, al)
        line += "  %s:%.2f(α=%.2f)" % (k, best[0], best[1])
    log(line)
logf.close()
