# 探针57：把 V̂ 的"全图偏置"减掉（只保留高于典型水平的局部凸起），再做亮度偏移
# 诊断依据（探针55）：V̂ 形状与真值相关 0.93，但均值 28.3 vs 真值 3.9 —— 偏移几乎全来自"全图偏置"
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr, save_img
from route4_dcp import veil_estimate

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\veil_debias.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def veil_debias(I, k=15, pct=5.0, sigma=8.0, q=50.0):
    V = veil_estimate(I, k, pct, sigma)
    return np.clip(V - np.percentile(V, q), 0, None)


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

# 先验证去偏置后 V̂ 的均值是否接近真值的 3.9
I = read_img(os.path.join(BL, "val_0062.jpg"))
T = read_img(os.path.join(GT, "val_0062.jpg"))
for q in (30.0, 50.0, 70.0):
    V = veil_debias(I, q=q)
    log("val_0062 去偏置 q=%.0f -> V̂ 均值 %.2f（真值 %.2f），非零占比 %.0f%%"
        % (q, V.mean(), (I.astype(np.float32) - T.astype(np.float32)).mean(axis=2).clip(0).mean(),
           100 * (V > 1).mean()))

log("")
log("%-6s %-6s %-8s %-8s %-8s %-8s" % ("分位q", "α", "强6", "弱6", "12图", "强6ΔE"))
best = (-9, None)
for q in (40.0, 50.0, 70.0):
    for al in (0.6, 0.9, 1.2, 1.5):
        ps_s, ps_w, des = [], [], []
        for tag, sub in [("强", strong), ("弱", weak)]:
            for nm in sub:
                I = read_img(os.path.join(BL, nm))
                T = read_img(os.path.join(GT, nm))
                V = veil_debias(I, q=q)
                O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
                O = luma_offset(O, I, 1.0)
                p = calc_psnr(O, T)
                (ps_s if tag == "强" else ps_w).append(p)
                if tag == "强":
                    des.append(de(O, T))
        m = np.mean(ps_s + ps_w)
        log("%-6.0f %-6.1f %-8.2f %-8.2f %-8.2f %-8.2f"
            % (q, al, np.mean(ps_s), np.mean(ps_w), m, np.mean(des)))
        if m > best[0]:
            best = (m, (q, al))
log("最优 %s ；对照 输入12图25.98，旧v2 强20.62/弱23.29" % str(best))

q, al = best[1]
rows = []
for nm in ["val_0062.jpg", "val_0064.jpg", "val_0006.jpg"]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_debias(I, q=q)
    O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
    O2 = luma_offset(O, I, 1.0)
    panels = [I, O, O2, T]
    tags = ["input %.1f" % calc_psnr(I, T), "debias %.1f" % calc_psnr(O, T),
            "+offset %.1f" % calc_psnr(O2, T), "GT"]
    small = []
    for qq, tg in zip(panels, tags):
        qq = cv2.resize(qq, (300, 190))
        cv2.putText(qq, tg, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(qq)
    rows.append(np.hstack(small))
save_img(os.path.join(OUT, "veil_debias_compare.png"), np.vstack(rows))
log("SAVED " + os.path.join(OUT, "veil_debias_compare.png"))
logf.close()
