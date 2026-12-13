# 面纱B 的组合方式三选一（弱/强子集均值定胜负）：
#   (a) 级联：解析管线输出再过 NN-C 去残余面纱（弱图已干净→V̂≈0→不伤）
#   (b) 幅值门控直接减：T = I - V̂ * clip((|V̂|-t)/t, 0, 1)，小面纱不减
#   (c) 解析与面纱B 各半融合
import os
import numpy as np
import cv2
import torch
from tools import read_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stageA_miansha import strong_subset
from stageB_veil_train import VeilNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = VeilNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnC_last.pth",
                               map_location=dev, weights_only=True))
net.eval()


def veil_hat(img):
    It = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    return V


def analytic(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    return xiufu(s2, M)


def to_u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


names = sorted(os.listdir(BL))
subs = [("weak", names[:6]), ("strong", strong_subset(names))]
for tag, sub in subs:
    acc = {k: [] for k in ["in", "ana", "cascade", "gated", "blend"]}
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        A = analytic(I)
        V1 = veil_hat(I)
        B = to_u8(I.astype(np.float32) - V1 * 255)
        # (a) 级联
        V2 = veil_hat(A)
        C = to_u8(A.astype(np.float32) - V2 * 255)
        # (b) 幅值门控
        mag = np.abs(V1).mean(axis=2, keepdims=True)
        g = np.clip((mag - 0.02) / 0.02, 0, 1)
        D = to_u8(I.astype(np.float32) - V1 * g * 255)
        # (c) 融合
        E = to_u8(0.5 * A.astype(np.float32) + 0.5 * B.astype(np.float32))
        acc["in"].append(calc_psnr(I, T))
        acc["ana"].append(calc_psnr(A, T))
        acc["cascade"].append(calc_psnr(C, T))
        acc["gated"].append(calc_psnr(D, T))
        acc["blend"].append(calc_psnr(E, T))
    m = {k: np.mean(v) for k, v in acc.items()}
    print("%s: 输入=%.2f 解析=%.2f 级联=%.2f 门控=%.2f 融合=%.2f" %
          (tag, m["in"], m["ana"], m["cascade"], m["gated"], m["blend"]), flush=True)
print("COMBINE DONE", flush=True)
