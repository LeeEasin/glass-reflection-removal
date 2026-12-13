# 探针56：把面纱从"绝对暗通道余量"改成"暗通道的局部凸起"（去掉场景本身的偏置）
# 旧：V̂ = D(I) − 全图低分位        -> 均值 28.3，真实只有 3.9，大 7 倍（探针55 诊断）
# 新：V̂ = clip(D(I) − 大尺度低通(D(I)), 0)  -> 只保留"D 比周围高出来的部分"，也就是真正的局部加性光
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr, save_img
from route4_dcp import dark_channel

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\veil_hp.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def veil_hp(I, k=15, sigma=60.0, post=8.0, gamma=1.0):
    # 暗通道的局部凸起：D 减去它自己的大尺度低通
    D = dark_channel(I, k).astype(np.float32)
    base = cv2.GaussianBlur(D, (0, 0), sigma)
    V = np.clip(D - base, 0, None)
    V = V ** gamma if gamma != 1.0 else V
    if post > 0:
        V = cv2.GaussianBlur(V, (0, 0), post)
    return V


def luma_offset(O, I, strength=1.0):
    lo = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    li = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32)
    off = (np.median(li[:, :, 0]) - np.median(lo[:, :, 0])) * strength
    lo[:, :, 0] = np.clip(lo[:, :, 0] + off, 0, 255)
    return cv2.cvtColor(lo.astype(np.uint8), cv2.COLOR_LAB2BGR)


def de(O, T):
    a = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(T, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.mean(np.sqrt(((a - b) ** 2).sum(axis=2))))


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]
weak = names[:6]

log("强6 / 弱6：不同 σ（低通尺度）与 α 下，带亮度偏移复原的 PSNR")
log("%-6s %-6s %-8s %-8s %-8s" % ("σ", "α", "强6", "弱6", "12图"))
best = (-9, None)
for sg in (30.0, 60.0, 100.0):
    for al in (0.4, 0.6, 0.8, 1.0):
        ps_s, ps_w = [], []
        for tag, sub in [("强", strong), ("弱", weak)]:
            for nm in sub:
                I = read_img(os.path.join(BL, nm))
                T = read_img(os.path.join(GT, nm))
                V = veil_hp(I, sigma=sg)
                O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
                O = luma_offset(O, I, 1.0)
                p = calc_psnr(O, T)
                (ps_s if tag == "强" else ps_w).append(p)
        m = np.mean(ps_s + ps_w)
        log("%-6.0f %-6.1f %-8.2f %-8.2f %-8.2f" % (sg, al, np.mean(ps_s), np.mean(ps_w), m))
        if m > best[0]:
            best = (m, (sg, al))
log("最优：%s" % str(best))
log("对照：输入 强18.78 弱33.18 12图25.98；旧 v2 强20.62 弱23.29")

# 出图：最优配置下 val_0062 全图五连
sg, al = best[1]
row = []
for nm in ["val_0062.jpg", "val_0064.jpg"]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_hp(I, sigma=sg)
    O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
    O2 = luma_offset(O, I, 1.0)
    panels = [I, O, O2, T]
    tags = ["input %.1f" % calc_psnr(I, T), "去面纱 %.1f" % calc_psnr(O, T),
            "+亮度偏移 %.1f" % calc_psnr(O2, T), "GT"]
    small = []
    for q, tg in zip(panels, tags):
        q = cv2.resize(q, (300, 190))
        cv2.putText(q, tg, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(q)
    row.append(np.hstack(small))
save_img(os.path.join(OUT, "veil_hp_compare.png"), np.vstack(row))
log("SAVED " + os.path.join(OUT, "veil_hp_compare.png"))
logf.close()
