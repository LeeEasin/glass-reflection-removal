# 探针59：换一个更贴合"肉眼"的面纱估计——亮度域的大核中值滤波
# 观察（探针58）：暗通道实际在测"亮度"，在真正的反射斑块上反而偏小 => 斑块去不掉、别处被压暗
# 新思路：反射斑块是"局部比周围亮的一块低频区域"，用 亮度 - 大核中值(亮度) 就能把它单独抠出来；
#         大核中值对"大面积的正常亮区"（天空/白墙）不敏感，因为它们自己就是中值。
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr, save_img

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\veil_median.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def veil_median(I, k=251, down=4):
    # 为了速度，在中值滤波前先降采样，再放大回来（中值是大尺度操作，降采样几乎无损）
    g = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    small = cv2.resize(g, (max(16, w // down), max(16, h // down)), interpolation=cv2.INTER_AREA)
    kk = max(3, (k // down) | 1)          # 中值核必须是奇数
    base = cv2.medianBlur(small, kk)
    base = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    V = np.clip(g.astype(np.float32) - base.astype(np.float32), 0, None)
    V = cv2.GaussianBlur(V, (0, 0), 6)     # 抹掉纹理毛刺，只留斑块
    return V


def luma_offset(O, I, s=1.0):
    a = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(I, cv2.COLOR_BGR2LAB).astype(np.float32)
    a[:, :, 0] = np.clip(a[:, :, 0] + (np.median(b[:, :, 0]) - np.median(a[:, :, 0])) * s, 0, 255)
    return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_LAB2BGR)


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

log("%-6s %-6s %-8s %-8s %-8s %-8s" % ("核k", "α", "强6", "弱6", "12图", "强6ΔE"))
best = (-9, None)
for k in (151, 251, 351):
    for al in (0.5, 0.8, 1.0):
        ps_s, ps_w, des = [], [], []
        for tag, sub in [("强", strong), ("弱", weak)]:
            for nm in sub:
                I = read_img(os.path.join(BL, nm))
                T = read_img(os.path.join(GT, nm))
                V = veil_median(I, k=k)
                O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
                O = luma_offset(O, I, 1.0)
                p = calc_psnr(O, T)
                (ps_s if tag == "强" else ps_w).append(p)
                if tag == "强":
                    des.append(de(O, T))
        m = np.mean(ps_s + ps_w)
        log("%-6d %-6.1f %-8.2f %-8.2f %-8.2f %-8.2f" % (k, al, np.mean(ps_s), np.mean(ps_w), m, np.mean(des)))
        if m > best[0]:
            best = (m, (k, al))
log("最优 %s；对照 输入12图25.98 / 旧v2 26.0 附近" % str(best))

k, al = best[1]
rows = []
for nm, crop in [("val_0062.jpg", (64, 736)), ("val_0064.jpg", (736, 736))]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    V = veil_median(I, k=k)
    O = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
    O = luma_offset(O, I, 1.0)
    y, x = crop
    S = 256
    small = []
    for q, t in [(I, "input %.1f" % calc_psnr(I, T)), (O, "median-veil %.1f" % calc_psnr(O, T)), (T, "GT")]:
        q = q[y:y + S, x:x + S].copy()
        cv2.putText(q, t, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(q)
    # 第三格放面纱估计热图，方便判断定位
    vq = V[y:y + S, x:x + S]
    hm = cv2.applyColorMap(np.clip(vq / 60 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.putText(hm, "veil est", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    small.insert(2, hm)
    rows.append(np.hstack(small))
save_img(os.path.join(OUT, "veil_median_compare.png"), np.vstack(rows))
log("SAVED " + os.path.join(OUT, "veil_median_compare.png"))
logf.close()
