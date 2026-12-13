# 探针55：把"亮度复原"拆成"只锚亮度"vs"连对比度一起拉回"，并试试更平滑的 V̂
# 现状问题：分位映射会把输出对比度也拉回输入（雾图）水平 => 画面发灰、反射区与周围反差不足
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr, save_img
from route4_dcp import veil_estimate, dark_channel

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\luma_modes.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def veil_smooth(I, k=15, pct=5.0, sigma=8.0, guided=0):
    # sigma 越大越平滑；guided>0 时再用导向滤波保住大边缘
    V = veil_estimate(I, k, pct, sigma)
    if guided > 0:
        V = cv2.ximgproc.guidedFilter(I, V.astype(np.float32), guided, 1e-3)
    return np.clip(V, 0, 255)


def luma_offset(O, I, strength=1.0):
    # 只在亮度通道加一个全局偏移：亮度对齐，对比度原样保留
    lo = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    li = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32)
    off = (np.median(li[:, :, 0]) - np.median(lo[:, :, 0])) * strength
    lo[:, :, 0] = np.clip(lo[:, :, 0] + off, 0, 255)
    return cv2.cvtColor(lo.astype(np.uint8), cv2.COLOR_LAB2BGR)


def luma_pct(O, I, strength=1.0):
    qs = [0, 5, 25, 50, 75, 95, 100]
    lo = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lo[:, :, 0]
    Li = cv2.cvtColor(I, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    qo, qi = np.percentile(L, qs), np.percentile(Li, qs)
    for i in range(1, len(qo)):
        if qo[i] <= qo[i - 1]:
            qo[i] = qo[i - 1] + 1e-3
        if qi[i] <= qi[i - 1]:
            qi[i] = qi[i - 1] + 1e-3
    lo[:, :, 0] = (1 - strength) * L + strength * np.interp(L, qo, qi)
    return cv2.cvtColor(np.clip(lo, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def de(O, T):
    a = cv2.cvtColor(O, cv2.COLOR_BGR2Lab).astype(np.float32)
    b = cv2.cvtColor(T, cv2.COLOR_BGR2Lab).astype(np.float32)
    return float(np.mean(np.sqrt(((a - b) ** 2).sum(axis=2))))


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]

variants = ["无复原", "分位映射0.85", "只偏移", "只偏移+导向V", "只偏移+重平滑V"]
acc = {v: [] for v in variants}
accE = {v: [] for v in variants}
for nm in strong:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_smooth(I, sigma=8.0)
    V2 = veil_smooth(I, sigma=24.0)
    Vg = veil_smooth(I, sigma=8.0, guided=60)
    outs = {}
    for tag, VV in [("分位映射0.85", V), ("只偏移", V), ("只偏移+导向V", Vg), ("只偏移+重平滑V", V2)]:
        O = np.clip(I.astype(np.float32) - 0.4 * VV[:, :, None], 0, 255).astype(np.uint8)
        if tag.startswith("分位"):
            outs[tag] = luma_pct(O, I, 0.85)
        else:
            outs[tag] = luma_offset(O, I, 1.0)
    outs["无复原"] = np.clip(I.astype(np.float32) - 0.4 * V[:, :, None], 0, 255).astype(np.uint8)
    for v in variants:
        acc[v].append(calc_psnr(outs[v], T))
        accE[v].append(de(outs[v], T))
log("%-14s %-8s %-8s" % ("方案", "PSNR", "ΔE"))
for v in variants:
    log("%-14s %-8.2f %-8.2f" % (v, np.mean(acc[v]), np.mean(accE[v])))

# 出图：val_0062 全图 + 放大裁剪
row = []
nm = "val_0062.jpg"
I = read_img(os.path.join(BL, nm))
T = read_img(os.path.join(GT, nm))
V = veil_smooth(I, sigma=8.0)
O0 = np.clip(I.astype(np.float32) - 0.4 * V[:, :, None], 0, 255).astype(np.uint8)
panels = [I, O0, luma_pct(O0, I, 0.85), luma_offset(O0, I, 1.0), T]
tags = ["input", "去面纱", "+分位映射", "+只偏移", "GT"]
small = []
for q, tg in zip(panels, tags):
    q = cv2.resize(q, (300, 168))
    cv2.putText(q, tg, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    small.append(q)
row.append(np.hstack(small))
save_img(os.path.join(OUT, "luma_modes.png"), np.vstack(row))
log("SAVED " + os.path.join(OUT, "luma_modes.png"))
logf.close()
