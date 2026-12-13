# 阶段5：三档先验对比（手工M / 学习M / oracle M），接同一条管线比最终效果
# oracle M = 用真值 T 算的 make_M_gt（上限参照）；学习 M = NN-A 对 I 的预测
# 用法：训练完后 conda run -n picture_process python stage5_compare.py
import os
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr, calc_ssim
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stage5_zhenzhi import make_M_gt
from stage5_model import MiniUNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\阶段5"
os.makedirs(OUT, exist_ok=True)
N = 6

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = MiniUNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnA_last.pth", map_location=dev))
net.eval()


def learn_M(I):
    t = torch.from_numpy(I.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
    with torch.no_grad():
        m = net(t)[0, 0].cpu().numpy()
    return np.clip(m, 0, 1)


def run_pipe(I, M):
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    s3 = xiufu(s2, M)
    return s2, s3


names = sorted(os.listdir(BL))[:N]
rows = []
for nm in names:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    Mh = make_M(I)          # 手工
    Ml = learn_M(I)         # 学习
    Mo = make_M_gt(I, T)    # oracle
    p = {}
    for tag, M in [("hand", Mh), ("learn", Ml), ("oracle", Mo)]:
        s2, s3 = run_pipe(I, M)
        p[tag] = calc_psnr(s3, T)
        if tag == "learn":
            panels = [I, s2, s3, T]
            tags = ["input", "stage2_learn", "stage3_learn", "gt"]
            small = []
            for q, tg in zip(panels, tags):
                q = cv2.resize(q, (384, 216))
                cv2.putText(q, tg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                small.append(q)
            save_img(os.path.join(OUT, "duibi_learn_%s" % nm), np.hstack(small))
            save_img(os.path.join(OUT, "M_learn_%s" % nm), (Ml * 255).astype(np.uint8))
    rows.append([nm, p["hand"], p["learn"], p["oracle"]])
    print("%s  hand=%.2f learn=%.2f oracle=%.2f" % (nm, p["hand"], p["learn"], p["oracle"]), flush=True)

a = np.array([[r[1], r[2], r[3]] for r in rows])
print("平均  hand=%.2f learn=%.2f oracle=%.2f" % tuple(a.mean(axis=0)))
print("COMPARE DONE")
