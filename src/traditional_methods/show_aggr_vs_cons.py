# 激进档 vs 保守档 同图对比（展示"去除力 vs 保真度"跷跷板）
# 保守=交付默认（gate0.05/beta1/eps0.1 + NN-C路由）
# 激进=gate0.3/beta3/lam0.002/eps0.01 + 色调回锚 + NN-C路由：力气大、色调锚松开，
#      鬼影/面纱擦得狠，但保真度下降
import os
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage1_jizhun import laplacian_l0
from stage3_xiufu import xiufu
from stageB_veil_train import VeilNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\最终对比"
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


def cascade(A):
    e_dummy = 1.0   # 对比图里两档都接级联，隔离"抑制力度"这一个变量
    V2 = veil_hat(A)
    return np.clip(A.astype(np.float32) - V2 * 255, 0, 255).astype(np.uint8)


def run(I, mode):
    M = make_M(I)
    if mode == "cons":
        s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
        A = xiufu(s2, M)
        e = float(np.abs(veil_hat(I)).mean())
        if e > TAU:
            A = cascade(A)
        return A
    # 激进端=最初的全局强平滑：无门控、无色调锚（eps=0）、不做修复
    # 这是"擦得掉"的唯一配置，代价是色调崩溃（跷跷板的另一端）
    A, _ = laplacian_l0(I, 0.002, eps_pix=0.0)
    return A


rows = []
for nm in ["val_0001.jpg", "val_0064.jpg"]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    C = run(I, "cons")
    G = run(I, "agg")
    panels = [I, C, G, T]
    tags = ["before", "cons %.1fdB" % calc_psnr(C, T),
            "aggr %.1fdB" % calc_psnr(G, T), "gt"]
    small = []
    for q, tg in zip(panels, tags):
        q = cv2.resize(q, (480, 270))
        cv2.putText(q, tg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        small.append(q)
    rows.append(np.hstack(small))
    print(nm, "cons=%.2f aggr=%.2f input=%.2f" %
          (calc_psnr(C, T), calc_psnr(G, T), calc_psnr(I, T)), flush=True)
save_img(os.path.join(OUT, "aggr_vs_cons.png"), np.vstack(rows))
print("saved")
