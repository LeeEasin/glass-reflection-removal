# 阶段4：四种传统风格引擎 + 置信调制
# 调制公式：F = (1-a*M')*Style(T) + a*M'*T
#   M' = max(M, |T - T_global|归一化)：手工地图 和 "自适应版与全局版分歧处" 取大，
#   捕捉"可能有残留"的区域；这些区域风格化淡一点，防止残留被妆容固化
import os
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stage1_jizhun import laplacian_l0

ALPHA = 0.7   # 调制强度：M'=1 的区域完全保留复原图，不化妆


def xdog_lines(gray, sigma=0.8, k=1.6, p=2.0, sharp=10.0, dead=0.0):
    # 线稿提取（XDoG 思想的简化版，探针16 定稿）：
    # 教科书 XDoG 的 d=g1-p*g2 在平坦区自带 (1-p)*g 偏移，整图被判成"有线"；
    # 改用带通能量 |g1-g2| 当线强度：平坦区=0、强边缘大，再取反得线稿（1=无线）
    g = gray.astype(np.float64) / 255.0
    g1 = cv2.GaussianBlur(g, (0, 0), sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), sigma * k)
    d = np.abs(g1 - g2)
    lines = np.clip(1 - np.maximum(d - dead, 0) * sharp, 0, 1)
    return lines


def fengge_youhua(img):
    # 油画：OpenCV contrib 现成的 oilPainting（Kuwahara 一族）
    # 若对方装的是普通 opencv-python（没有 xphoto），退化为保边风格化，保证 Demo 不报错
    if hasattr(cv2, "xphoto") and hasattr(cv2.xphoto, "oilPainting"):
        return cv2.xphoto.oilPainting(img, 8, 7)
    return cv2.stylization(img, sigma_s=60, sigma_r=0.45)


def fengge_manhua(img):
    # 漫画：平涂色块 + 强线稿
    # 探针16 定稿：均值漂移做平涂；线稿用 Sobel 幅值（比带通在软焦图上稳），
    # 归一化后取反，只压暗真正的强边缘
    base = cv2.pyrMeanShiftFiltering(img, 12, 40)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    e = np.sqrt(gx * gx + gy * gy) / 255.0
    lines = np.clip(1 - e * 2.5, 0.35, 1)[:, :, None]   # 强边缘压到0.35，其余保持
    out = base.astype(np.float64) * lines
    return np.clip(out, 0, 255).astype(np.uint8)


def fengge_shuimo(img):
    # 水墨：灰度分五档（墨分五色）+ 线稿 + 宣纸纹理（固定随机种子，可复现）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    levels = np.round(gray * 4) / 4.0                # 五档量化
    ink = (levels * 255).astype(np.uint8)
    ink3 = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR).astype(np.float64)
    lines = xdog_lines(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), sigma=1.0, sharp=14.0, dead=0.02)[:, :, None]
    ink3 = ink3 * (0.55 + 0.45 * lines)              # 线稿压暗
    rng = np.random.RandomState(7)
    paper = rng.normal(245, 6, img.shape[:2])        # 宣纸底纹
    paper = cv2.GaussianBlur(paper, (0, 0), 1.0)[:, :, None]
    out = ink3 * 0.85 + paper * 0.15                 # screen 感的叠纸
    return np.clip(out, 0, 255).astype(np.uint8)


def fengge_saibo(img):
    # 赛博朋克：通道调色（抬蓝压绿抬红=霓虹）+ 提对比 + bloom 辉光
    f = img.astype(np.float64)
    f = f * np.array([1.15, 0.90, 1.10])[None, None, :]   # BGR，探针15：收一点防过饱和
    f = (f - 128) * 1.15 + 128                              # 提对比
    f = np.clip(f, 0, 255)
    gray = cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    bright = np.clip((gray.astype(np.float64) - 180) / 75, 0, 1)[:, :, None]
    bloom = cv2.GaussianBlur(bright * f / 255.0, (0, 0), 12.0)
    out = f + bloom * 80.0                                  # screen 叠加辉光
    return np.clip(out, 0, 255).astype(np.uint8)


FENGGES = [("youhua", fengge_youhua), ("manhua", fengge_manhua),
           ("shuimo", fengge_shuimo), ("saibo", fengge_saibo)]


def make_Mprime(I, T, M):
    # 残差风险图：自适应版 T 与全局版 T_global 的分歧处 = 可能有残留的地方
    Tg, _ = laplacian_l0(I, 0.001, eps_pix=0.1)
    diff = np.abs(T.astype(np.float64) - Tg.astype(np.float64)).mean(axis=2) / 255.0
    diff = diff / (diff.max() + 1e-8)
    Mp = np.maximum(M, diff)
    return cv2.GaussianBlur(Mp, (0, 0), 2.0)


def full_pipe(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    T = xiufu(s2, M)
    return T, M


if __name__ == "__main__":
    OUT = r"D:\数字图像处理大作业\反射去除\结果\阶段4"
    os.makedirs(OUT, exist_ok=True)
    BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
    for nm in ["val_0001.jpg", "val_0064.jpg"]:
        I = read_img(os.path.join(BL, nm))
        T, M = full_pipe(I)
        Mp = make_Mprime(I, T, M)
        panels = [I, T]
        tags = ["input", "restored"]
        for fname, fn in FENGGES:
            S = fn(T)
            w = (ALPHA * Mp)[:, :, None]              # 调制权重图
            F = S.astype(np.float64) * (1 - w) + T.astype(np.float64) * w
            panels.append(np.clip(F, 0, 255).astype(np.uint8))
            tags.append(fname)
        small = []
        for q, tg in zip(panels, tags):
            q = cv2.resize(q, (300, 169))
            cv2.putText(q, tg, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            small.append(q)
        save_img(os.path.join(OUT, "fengge_%s" % nm), np.hstack(small))
        print(nm, "done")
    print("STAGE4 DONE")
