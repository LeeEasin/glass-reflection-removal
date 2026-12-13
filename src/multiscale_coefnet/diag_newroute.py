# 新路线选型前的数据诊断：两种"新证据源"在本数据上到底存不存在
#   证据源1：鬼影（ghosting）—— 反射层是不是"自身的模糊/平移副本"（Shih CVPR15 的前提）
#            检验方法：梯度幅值的归一化自相关，若在某个小位移处出现峰值 => 有鬼影
#            注意：这不是 Shih 方法的实现（Shih 检测成对局部边缘+估位移+优化分离），
#                  只是"数据集里有没有鬼影峰"的诊断；且 R 用 clip(I−T) 会引入人工边缘、
#                  统一缩到 480px 会让小位移掉出搜索半径，结论只能当弱证据。
#   证据源2：暗通道（dark channel）—— 反射是加性光，会把"最暗通道"整体抬高（He TPAMI11 / 2023 暗通道稀疏先验的前提）
#            检验方法：把真实反射层 V=I−T 与"暗通道差分 D(I)−D(T)"做相关，看暗通道能否估出反射层
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
from tools import read_img

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
RBL = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\blended"
RGT = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\newroute_diag.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def grad_mag(x):
    # 灰度梯度幅值，中心差分
    g = x.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def shift(img, dy, dx):
    # 循环平移（等价周期边界）
    return np.roll(np.roll(img, dy, axis=0), dx, axis=1)


def ghost_bump(img, rmax=14):
    # 沿 8 个方向、半径 r 做归一化自相关，返回"局部凸起"的最大值
    # 鬼影 = 反射在不同位移处被复制一份 => 自相关在 r≈|d| 处出现峰
    G = grad_mag(img)
    G = G - G.mean()
    den = (G * G).sum() + 1e-9
    best = -1.0
    bestinfo = ("", 0, 0)
    for k in range(8):
        th = np.pi * k / 8.0
        prof = []
        for r in range(2, rmax + 1):
            dy = int(round(r * np.sin(th)))
            dx = int(round(r * np.cos(th)))
            c = float((G * shift(G, dy, dx)).sum() / den)
            prof.append(c)
        prof = np.array(prof)
        # 凸起 = 该半径的相关 减去 左右邻半径的线性插值（去掉自然图像的缓慢衰减）
        for i in range(2, len(prof) - 2):
            bump = prof[i] - 0.5 * (prof[i - 2] + prof[i + 2])
            if bump > best:
                best = bump
                bestinfo = ("θ=%d°" % int(th * 180 / np.pi), i + 2, prof[i])
    return best, bestinfo


def dark_channel(x, k=9):
    # 暗通道：先取三通道最小，再取 k×k 局部最小（腐蚀）
    m = x.min(axis=2)
    return cv2.erode(m, np.ones((k, k), np.uint8))


def dcp_test(I, T):
    # 反射层 V=I−T 与 D(I)−D(T) 的块级相关；同时看 V 的三通道是否近似共同（加性白光）
    V = I.astype(np.float32) - T.astype(np.float32)
    DI = dark_channel(I)
    DT = dark_channel(T)
    dD = (DI - DT).astype(np.float32)
    # 16×16 块均值，避免逐像素噪声
    bs = 16
    h, w = V.shape[:2]
    hh, ww = h // bs * bs, w // bs * bs
    a = V[:hh, :ww].mean(axis=2).reshape(hh // bs, bs, ww // bs, bs).mean(axis=(1, 3)).ravel()
    b = dD[:hh, :ww].reshape(hh // bs, bs, ww // bs, bs).mean(axis=(1, 3)).ravel()
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 0.0
    # 加性白光程度：三通道反射的标准差 / 均值绝对值
    ch_std = float(V.std(axis=2).mean())
    ch_mean = float(np.abs(V.mean(axis=2)).mean())
    return corr, ch_mean / (ch_std + 1e-6), float(np.abs(V).mean())


def run_set(tag, blpath, gtpath, names):
    log("")
    log("========== %s ==========" % tag)
    log("%-14s %-8s %-8s %-32s %-8s %-8s" % ("图片", "R鬼影峰", "T鬼影峰", "峰值位置(R)", "DCP相关", "加性比"))
    for nm in names:
        I = read_img(os.path.join(blpath, nm))
        T = read_img(os.path.join(gtpath, nm))
        if I.shape != T.shape:
            T = cv2.resize(T, (I.shape[1], I.shape[0]))
        # 统一到较小尺寸，控制耗时
        sc = min(1.0, 480.0 / max(I.shape[:2]))
        if sc < 1.0:
            I = cv2.resize(I, None, fx=sc, fy=sc)
            T = cv2.resize(T, None, fx=sc, fy=sc)
        # 注意：这里对 R 做了 clip+uint8，负 V 会被截掉（零交叉处产生人工边缘）；
        # 仅用于诊断，不代表 Shih 的输入处理
        R = np.clip(I.astype(np.float32) - T.astype(np.float32), 0, 255).astype(np.uint8)
        gR, info = ghost_bump(R)
        gT, _ = ghost_bump(T)
        corr, ratio, vmag = dcp_test(I, T)
        log("%-14s %-8.3f %-8.3f %-32s %-8.3f %-8.2f  (|V|avg=%.1f)"
            % (nm, gR, gT, "%s r=%d c=%.3f" % info, corr, ratio, vmag))


names_all = sorted(os.listdir(BL))
run_set("OpenRR-5k 弱反光（前6）", BL, GT, names_all[:6])
# 强反光：按 |I−T| 能量选
en = []
for nm in names_all:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
run_set("OpenRR-5k 强反光（前6）", BL, GT, [n for _, n in en[:6]])
run_set("Real20（真拍）", RBL, RGT, sorted(os.listdir(RBL)))
logf.close()
