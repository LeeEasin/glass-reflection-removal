# 预计算 NN-C 的面纱监督 V_gt 缓存（探针19的提速方案）
# 瓶颈分析：每样本在 CPU 上现算 sigma=16 高斯模糊（约340M次乘加）+ 两次JPEG解码，
# GPU 被饿死（利用率0%）。把贵的模糊离线算好：
#   先把 R=I-T 降到1/4分辨率，再 blur(sigma=4)（等价于全分辨率 sigma=16），
#   存 uint8（偏移128、限幅±0.5），5000张约550MB
import os
import numpy as np
import cv2
from tools import read_img, write_img

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\V_gt_cache"
os.makedirs(OUT, exist_ok=True)

names = sorted(os.listdir(BL))
for i, nm in enumerate(names):
    dst = os.path.join(OUT, nm.replace(".jpg", ".npy"))
    if os.path.exists(dst):
        continue
    I = read_img(os.path.join(BL, nm)).astype(np.float32) / 255.0
    T = read_img(os.path.join(GT, nm)).astype(np.float32) / 255.0
    R = I - T
    h, w = R.shape[:2]
    Rq = cv2.resize(R, (max(w // 4, 8), max(h // 4, 8)))
    Vq = cv2.GaussianBlur(Rq, (0, 0), 4.0)          # 1/4分辨率 sigma=4 == 全分辨率 sigma=16
    Vq = np.clip(Vq, -0.5, 0.5)
    Vq8 = np.round(Vq * 255 + 128).astype(np.uint8)
    np.save(dst, Vq8)
    if (i + 1) % 1000 == 0:
        print("cached", i + 1, flush=True)
print("CACHE DONE", len(names), flush=True)
