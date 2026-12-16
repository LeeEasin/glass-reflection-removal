# 方案A（传统、零训练）：低频面纱分离
# 思路：面纱是"加性、正、平滑"的低频 bump。
#   低频 L = 大sigma模糊(I)；无面纱的底 base = 大核形态学开运算(L)
#   （开运算去掉比核小的亮 bump=面纱，保留比核宽的大尺度背景如天空渐变）
#   面纱 veil = L - base；去掉它 T = I - veil*strength = base + 高频H
# 不需要反光掩膜（手工M在面纱区≈0，用不了），这是它相对探针13的关键区别
# ----------------------------------------------------------------------------
# 方案A（零训练、纯传统）：低频面纱分离。
# 核心参数：sigma=16（低频尺度，GaussianBlur 的大小）、ksize=61（开运算核，
#   必须大于面纱亮斑的宽度才会把它去掉）、strength=1.0（减去面纱的比例）。
# 输出：去面纱图 T = clip(I - max(L - base, 0) * strength, 0, 255)。
# 数据路径：val_300 弱/强各 6 张（强子集按 |I-T| 能量降序取前 6 张），
#   结果图写到 结果/方案A面纱/，主脚本打印每张与平均 PSNR。
# 说明：本文件路径写死为课程实验环境；复现时请改 BL/GT/OUT 三个常量。
# ----------------------------------------------------------------------------
import os
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr, calc_ssim

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\方案A面纱"
os.makedirs(OUT, exist_ok=True)


# 低频面纱分离：L=GaussianBlur(I,σ)；base=对 L 逐通道做椭圆核开运算（去掉比核窄的亮斑）；veil=max(L-base,0)；返回 clip(I-veil*strength) 的 uint8 图。
def qu_miansha(I, sigma=16, ksize=61, strength=1.0):
    I = I.astype(np.float64)
    L = cv2.GaussianBlur(I, (0, 0), sigma)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    base = np.zeros_like(L)
    for c in range(3):
        # 开运算在 uint8 上做（形态学要求），再回 float
        Lu = np.clip(L[:, :, c], 0, 255).astype(np.uint8)
        base[:, :, c] = cv2.morphologyEx(Lu, cv2.MORPH_OPEN, kernel).astype(np.float64)
    veil = np.clip(L - base, 0, None)          # 面纱只加不减，取正部
    T = I - veil * strength
    return np.clip(T, 0, 255).astype(np.uint8)


# 按 |I-T| 平均绝对误差（反射强度）从大到小取前 k 个文件名，得到强反光子集。
def strong_subset(names, k=6):
    e = []
    for nm in names:
        I = read_img(os.path.join(BL, nm)).astype(np.float64)
        T = read_img(os.path.join(GT, nm)).astype(np.float64)
        e.append((np.abs(I - T).mean(), nm))
    e.sort(reverse=True)
    return [nm for _, nm in e[:k]]


if __name__ == "__main__":
    names = sorted(os.listdir(BL))
    sub = strong_subset(names)
    rows = []
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        # 固定配置报数（不按图挑参数，避免测试集调参）；k/st 敏感性另打印
        out = qu_miansha(I, ksize=61, strength=1.0)
        p = calc_psnr(out, T)
        pin = calc_psnr(I, T)
        rows.append([pin, p])
        print("%s 输入=%.2f 面纱A=%.2f" % (nm, pin, p), flush=True)
        if nm == sub[0]:
            for ks, st in [(41, 1.0), (91, 1.0), (61, 0.7)]:
                o2 = qu_miansha(I, ksize=ks, strength=st)
                print("   敏感性 k=%d st=%.1f -> %.2f" % (ks, st, calc_psnr(o2, T)), flush=True)
            panels = [I, out, T]
            tags = ["input", "veilA", "gt"]
            small = []
            for q, tg in zip(panels, tags):
                q = cv2.resize(q, (384, 216))
                cv2.putText(q, tg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                small.append(q)
            save_img(os.path.join(OUT, "veilA_%s" % nm), np.hstack(small))
    a = np.array(rows)
    print("强子集平均 输入=%.2f 面纱A=%.2f" % (a[:, 0].mean(), a[:, 1].mean()), flush=True)
    print("VEIL A DONE", flush=True)
