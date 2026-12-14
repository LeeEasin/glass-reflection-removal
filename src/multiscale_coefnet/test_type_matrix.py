# 决定性实验：反射类型 × 方法 矩阵
#   边缘型反射：I = T + α·blur(R_photo, σ=2)      —— 有真实边缘（照片型反射）
#   面纱型反射：I = T + α·blur(R_photo, σ=40)     —— 平缓低频（真实玻璃面纱的形态）
#   方法：路线1(抑制) / 路线2(相对平滑度) / 路线3(梯度分配,oracle p) / NN-C(学习低频,直接减)
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
import torch
from tools import read_img, calc_psnr
from stage1_jizhun import laplacian_l0
from relsmo import relsmo
from assign_sep import assign_separate, oracle_p
from stageB_veil_train import VeilNet

TRB = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TRG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = VeilNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnC_last.pth",
                               map_location=dev, weights_only=True))
net.eval()
names = sorted(os.listdir(TRG))[:3]


def veil_pred(I):
    h, w = I.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    Ip = np.pad(I, ((0, ph), (0, pw), (0, 0)), mode="edge")
    It = torch.from_numpy(Ip.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    return V[:h, :w, :]


print("类型 | 图 | α | 输入 | r1 | r2 | r3oracle | NN-C", flush=True)
res = {"edge": [], "veil": []}
for typ, sigma in [("edge", 2), ("veil", 40)]:
    for k, nm in enumerate(names):
        T = read_img(os.path.join(TRG, nm))
        R = cv2.resize(read_img(os.path.join(TRB, names[(k + 1) % 3])), (T.shape[1], T.shape[0]))
        Rb = cv2.GaussianBlur(R.astype(np.float64), (0, 0), sigma)
        for alpha in [0.15, 0.3]:
            I = np.clip(T.astype(np.float64) + alpha * Rb, 0, 255).astype(np.uint8)
            r1, _ = laplacian_l0(I, 0.001, eps_pix=0.1)
            r2, _ = relsmo(I, 50.0, 0.05)
            po = oracle_p(I, T)
            r3, _ = assign_separate(I, po)
            V = veil_pred(I)
            r4 = np.clip(I.astype(np.float32) - V * 255, 0, 255).astype(np.uint8)
            v = [calc_psnr(I, T), calc_psnr(r1, T), calc_psnr(r2, T),
                 calc_psnr(r3, T), calc_psnr(r4, T)]
            res[typ].append(v)
            print("%s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f" % (typ, nm[:11], alpha, *v), flush=True)
for typ in ["edge", "veil"]:
    a = np.array(res[typ])
    g = (a - a[:, :1]).mean(axis=0)[1:]
    print("\n【%s型】平均增益: r1 %+.2f | r2 %+.2f | r3(oracle) %+.2f | NN-C %+.2f" %
          (typ, g[0], g[1], g[2], g[3]), flush=True)
print("TYPE MATRIX DONE", flush=True)
