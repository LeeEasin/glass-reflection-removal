# 阶段5补：强反光子集上的三档对比
# 选法（公平、先看数据不看方法）：用真值差 ||I-T|| 的均值当"反光能量"，取 val_300 里最大的6张
# 假设：弱反光图上 M 质量不是瓶颈（oracle 也只+0.06dB），强反光才是 M 的主战场
import os
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stage5_zhenzhi import make_M_gt
from stage5_model import MiniUNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\阶段5"
os.makedirs(OUT, exist_ok=True)

names = sorted(os.listdir(BL))
energy = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float64)
    T = read_img(os.path.join(GT, nm)).astype(np.float64)
    energy.append((np.abs(I - T).mean(), nm))
energy.sort(reverse=True)
top = [nm for _, nm in energy[:6]]
print("强反光子集:", top, ["%.1f" % e for e, _ in energy[:6]])

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = MiniUNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnA_last.pth", map_location=dev, weights_only=True))
net.eval()


def learn_M(I):
    t = torch.from_numpy(I.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
    with torch.no_grad():
        m = net(t)[0, 0].cpu().numpy()
    return np.clip(m, 0, 1)


rows = []
for nm in top:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    Mh = make_M(I)
    Ml = learn_M(I)
    Mo = make_M_gt(I, T)
    p = {}
    for tag, M in [("hand", Mh), ("learn", Ml), ("oracle", Mo)]:
        s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
        s3 = xiufu(s2, M)
        p[tag] = calc_psnr(s3, T)
        if tag == "hand":
            panels = [I, s3, T]
            tags = ["input", "hand_pipe", "gt"]
            small = []
            for q, tg in zip(panels, tags):
                q = cv2.resize(q, (384, 216))
                cv2.putText(q, tg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                small.append(q)
            save_img(os.path.join(OUT, "strong_%s" % nm), np.hstack(small))
    pin = calc_psnr(I, T)
    rows.append([nm, pin, p["hand"], p["learn"], p["oracle"]])
    print("%s  输入=%.2f hand=%.2f learn=%.2f oracle=%.2f" % (nm, pin, p["hand"], p["learn"], p["oracle"]), flush=True)

a = np.array([[r[1], r[2], r[3], r[4]] for r in rows])
print("强子集平均  输入=%.2f hand=%.2f learn=%.2f oracle=%.2f" % tuple(a.mean(axis=0)))
print("STRONG DONE")
