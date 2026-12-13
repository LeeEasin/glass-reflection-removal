# 出一组"处理前 / 处理后 / 真值"对照图（当前交付默认=解析门控+NN-C路由）
import os
import numpy as np
import cv2
import torch
from tools import read_img, save_img
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stageB_veil_train import VeilNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\最终对比"
os.makedirs(OUT, exist_ok=True)
TAU = 0.0137

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = VeilNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnC_last.pth",
                               map_location=dev, weights_only=True))
net.eval()


def veil_hat(img):
    h, w = img.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    Ip = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    It = torch.from_numpy(Ip.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    return V[:h, :w, :]


def traditional_methods(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    A = xiufu(s2, M)
    e = float(np.abs(veil_hat(I)).mean())
    if e > TAU:
        V2 = veil_hat(A)
        A = np.clip(A.astype(np.float32) - V2 * 255, 0, 255).astype(np.uint8)
    return A


picks = [("val_0001.jpg", "weak ghost"), ("val_0002.jpg", "weak2"),
         ("val_0064.jpg", "strong veil"), ("val_0035.jpg", "strong2")]
rows = []
for nm, tag in picks:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    O = traditional_methods(I)
    panels, tags = [I, O, T], ["before", "traditional_methods", "gt"]
    small = []
    for q, tg in zip(panels, tags):
        q = cv2.resize(q, (480, 270))
        cv2.putText(q, tg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(q, tag, (8, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        small.append(q)
    rows.append(np.hstack(small))
    # 单张存大图
    save_img(os.path.join(OUT, "ours_%s" % nm), O)
big = np.vstack(rows)
save_img(os.path.join(OUT, "before_after_4cases.png"), big)
print("saved", big.shape)
