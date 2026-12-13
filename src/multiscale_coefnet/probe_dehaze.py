# 探针61：把反射面纱当作"雾"来做 —— 经典暗通道去雾（He TPAMI2011）
# 为什么换公式：之前只做"减法" I−αV̂，减光只会整体降对比 => 画面发灰、斑块与周围仍有落差
# 去雾公式 J = (I − A)/t + A 会同时去掉加性光并把对比度/饱和度"放大"回来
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
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\dehaze.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def dark_channel(img, k=15):
    return cv2.erode(img.min(axis=2), np.ones((k, k), np.uint8))


def dehaze(I, k=15, omega=0.95, t0=0.25, guide=True):
    # 1) 空气光 A：暗通道最亮的那 0.1% 像素，取它们在原图里的均值
    Iu = I.astype(np.float32)
    D = dark_channel(Iu, k)
    n = max(1, int(0.001 * D.size))
    idx = np.argpartition(D.ravel(), -n)[-n:]
    A = np.array([Iu[:, :, c].ravel()[idx].mean() for c in range(3)], np.float32)
    A = np.clip(A, 1, 255)
    # 2) 透射率 t = 1 − ω·min_c(I/A)
    norm = np.clip(Iu / A[None, None, :], 0, 1)
    t = 1.0 - omega * dark_channel(norm, k)
    if guide:
        t = cv2.ximgproc.guidedFilter(Iu.astype(np.uint8), t.astype(np.float32), 60, 1e-3)
    t = np.clip(t, t0, 1.0)
    # 3) 复原 J = (I − A)/t + A
    J = (Iu - A[None, None, :]) / t[:, :, None] + A[None, None, :]
    return np.clip(J, 0, 255).astype(np.uint8), A, t


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]
weak = names[:6]

log("%-6s %-6s %-6s %-8s %-8s %-8s" % ("k", "omega", "t0", "强6", "弱6", "12图"))
best = (-9, None)
for k in (15, 21):
    for om in (0.85, 0.95):
        for t0 in (0.2, 0.3, 0.45):
            ps_s, ps_w = [], []
            for tag, sub in [("强", strong), ("弱", weak)]:
                for nm in sub:
                    I = read_img(os.path.join(BL, nm))
                    T = read_img(os.path.join(GT, nm))
                    J, A, t = dehaze(I, k=k, omega=om, t0=t0)
                    p = calc_psnr(J, T)
                    (ps_s if tag == "强" else ps_w).append(p)
            m = np.mean(ps_s + ps_w)
            log("%-6d %-6.2f %-6.2f %-8.2f %-8.2f %-8.2f" % (k, om, t0, np.mean(ps_s), np.mean(ps_w), m))
            if m > best[0]:
                best = (m, (k, om, t0))
log("最优 %s；对照 输入 强18.78 弱33.18 12图25.98" % str(best))

k, om, t0 = best[1]
rows = []
for nm, crop in [("val_0062.jpg", (64, 736)), ("val_0064.jpg", (736, 736))]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    J, A, t = dehaze(I, k=k, omega=om, t0=t0)
    y, x = crop
    S = 256
    small = []
    for q, tg in [(I, "input %.1f" % calc_psnr(I, T)), (J, "dehaze %.1f" % calc_psnr(J, T)), (T, "GT")]:
        q = q[y:y + S, x:x + S].copy()
        cv2.putText(q, tg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(q)
    tv = cv2.applyColorMap(np.clip(t[y:y + S, x:x + S] * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.putText(tv, "t", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    small.insert(2, tv)
    rows.append(np.hstack(small))
    log("%s A=%s" % (nm, np.round(A, 1)))
save_img(os.path.join(OUT, "dehaze_compare.png"), np.vstack(rows))
log("SAVED " + os.path.join(OUT, "dehaze_compare.png"))
logf.close()
