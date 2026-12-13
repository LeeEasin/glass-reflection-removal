# 方案B对比：学习面纱 V̂ 重组 T = I - V̂，与 输入/解析管线/传统面纱A 同表对比
import os
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr, calc_ssim
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stageA_miansha import qu_miansha, strong_subset
from stageB_veil_train import VeilNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\方案B面纱"
os.makedirs(OUT, exist_ok=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = VeilNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnC_last.pth",
                               map_location=dev, weights_only=True))
net.eval()


def veilB(I):
    It = torch.from_numpy(I.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    T = I.astype(np.float32) / 255.0 - V
    return (np.clip(T, 0, 1) * 255).astype(np.uint8)


def analytic(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    return xiufu(s2, M)


if __name__ == "__main__":
    names = sorted(os.listdir(BL))
    for tag, sub in [("strong", strong_subset(names)), ("weak", names[:6])]:
        rows = []
        for nm in sub:
            I = read_img(os.path.join(BL, nm))
            T = read_img(os.path.join(GT, nm))
            pa = calc_psnr(analytic(I), T)
            pA = calc_psnr(qu_miansha(I), T)
            pB = calc_psnr(veilB(I), T)
            pin = calc_psnr(I, T)
            rows.append([pin, pa, pA, pB])
            print("%s %s 输入=%.2f 解析=%.2f 面纱A=%.2f 面纱B=%.2f" % (tag, nm, pin, pa, pA, pB), flush=True)
            if nm == sub[0]:
                panels = [I, analytic(I), qu_miansha(I), veilB(I), T]
                tags = ["input", "analytic", "veilA", "veilB", "gt"]
                small = []
                for q, tg in zip(panels, tags):
                    q = cv2.resize(q, (300, 169))
                    cv2.putText(q, tg, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    small.append(q)
                save_img(os.path.join(OUT, "veil_%s_%s" % (tag, nm)), np.hstack(small))
        a = np.array(rows)
        print("%s 平均 输入=%.2f 解析=%.2f 面纱A=%.2f 面纱B=%.2f" %
              (tag, a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()), flush=True)
    print("VEIL B COMPARE DONE", flush=True)
