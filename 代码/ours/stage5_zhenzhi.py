# 阶段5：给 NN-A 造"标准答案"（伪真值 M_gt）
# 数据集每对图：I=带反光照片, T=干净照片，线性模型 I=T+R => R=I-T 就是反光层
# M_gt 的定义抄手工 make_M 的配方，但作用在 R 上（RINet 的结论：反光照度决定反光强度）
# 这样网络和手工地图口径一致，对比才公平；全程不用人标
import os
import numpy as np
import cv2
from tools import read_img, write_img

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\M_gt"
os.makedirs(OUT, exist_ok=True)


def make_M_gt(I, T):
    R = I.astype(np.float64) - T.astype(np.float64)
    # 线索1：反光层自己的边缘，模糊一次后比值（反光本来就糊，比值大）
    gR = cv2.cvtColor(np.clip(R, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    gx = cv2.Sobel(gR, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gR, cv2.CV_64F, 0, 1, ksize=3)
    e0 = np.sqrt(gx * gx + gy * gy)
    e0 = e0 / (e0.max() + 1e-8)
    gb = cv2.GaussianBlur(gR, (0, 0), 3.0)
    gx2 = cv2.Sobel(gb, cv2.CV_64F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(gb, cv2.CV_64F, 0, 1, ksize=3)
    e2 = np.sqrt(gx2 * gx2 + gy2 * gy2)
    e2 = e2 / (e2.max() + 1e-8)
    r = e2 / (e0 + 1e-4)
    r = (r - r.min()) / (r.max() - r.min() + 1e-8)
    w = 1.0 - e0
    presence = np.clip(e0 / 0.15, 0, 1)
    M = (0.6 * r + 0.4 * w) * presence
    # 线索2：反光照度（R 的亮度偏离），直接体现"反光有多亮"
    lum = np.abs(R).mean(axis=2) / 255.0
    M = np.clip(M + 0.8 * np.clip(lum / 0.2, 0, 1), 0, 1)
    M = cv2.GaussianBlur(M, (0, 0), 2.0)
    return np.clip(M, 0, 1)


if __name__ == "__main__":
    names = sorted(os.listdir(BL))
    for i, nm in enumerate(names):
        dst = os.path.join(OUT, nm.replace(".jpg", ".png"))
        if os.path.exists(dst):
            continue
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        M = make_M_gt(I, T)
        write_img(dst, (M * 255).astype(np.uint8))   # 中文路径必须走 imencode+tofile（探针9）
        if (i + 1) % 500 == 0:
            print("done", i + 1)
    print("M_gt ALL DONE", len(names))
