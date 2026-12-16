# 路线对比：输入 / 路线1(交付默认: 解析门控+NN-C路由) / 路线2(相对平滑度) / 真值
# 强子集6张 + 弱子集6张，同表 PSNR/SSIM + 每张四联对照图
# ----------------------------------------------------------------------------
# 内容：在验证集弱/强各 6 张上对比 输入 / 路线1(交付默认) / 路线2(相对平滑度) / 真值：
#   - 打印每张与子集平均 PSNR；SSIM 一并写入 结果/路线对比/route_compare.csv；
#   - 每张输出四联对比图 cmp_<子集>_<文件名>.png。
# 常量：TAU=0.0137 是路线1 级联 NN-C 面纱的门控阈值（与 pipeline_entry 保持一致）。
# 函数：
#   route1(I)  解析门控 +（NN-C 能量超阈时）二次去面纱；
#   route2(I)  relsmo 默认参数(lam=50, thr=0.05) 取 L1 作为背景输出。
# 注意：该脚本直接依赖同目录上一级的 traditional_methods 与权重文件 nnC_last.pth。
# ----------------------------------------------------------------------------
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import csv
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr, calc_ssim
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stageB_veil_train import VeilNet
from relsmo import relsmo

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线对比"
os.makedirs(OUT, exist_ok=True)
TAU = 0.0137

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = VeilNet().to(dev)
net.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnC_last.pth",
                               map_location=dev, weights_only=True))
net.eval()


# NN-C 推理全分辨率面纱 V̂：pad 到 8 的倍数前向，再裁回 H×W×3。
def veil_hat(img):
    h, w = img.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    Ip = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
    It = torch.from_numpy(Ip.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        V = net(It)[0].permute(1, 2, 0).cpu().numpy()
    return V[:h, :w, :]


# 路线1（交付默认）：make_M → 自适应 L0 → xiufu；若 e=mean|V̂(I)|>TAU，再对修复结果减一次 V̂(A)。
def route1(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    A = xiufu(s2, M)
    if float(np.abs(veil_hat(I)).mean()) > TAU:
        V2 = veil_hat(A)
        A = np.clip(A.astype(np.float32) - V2 * 255, 0, 255).astype(np.uint8)
    return A


# 路线2：Li & Brown 相对平滑度分离，取 L1（背景/透射层）作为输出；lam=50、thr=0.05 为官方默认参数。
def route2(I):
    L1, _ = relsmo(I)          # 官方默认 lam=50 thr=0.05
    return L1


names = sorted(os.listdir(BL))
energy = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float64)
    T = read_img(os.path.join(GT, nm)).astype(np.float64)
    energy.append((np.abs(I - T).mean(), nm))
energy.sort(reverse=True)
strong = [nm for _, nm in energy[:6]]
weak = names[:6]

rows = []
for tag, sub in [("weak", weak), ("strong", strong)]:
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        R1 = route1(I)
        R2 = route2(I)
        rows.append([tag, nm,
                     round(calc_psnr(I, T), 2), round(calc_ssim(I, T), 4),
                     round(calc_psnr(R1, T), 2), round(calc_ssim(R1, T), 4),
                     round(calc_psnr(R2, T), 2), round(calc_ssim(R2, T), 4)])
        print("%s %s 输入=%.2f 路线1=%.2f 路线2=%.2f" %
              (tag, nm, rows[-1][2], rows[-1][4], rows[-1][6]), flush=True)
        panels = [I, R1, R2, T]
        tags = ["input", "route1", "route2", "gt"]
        small = []
        for q, tg in zip(panels, tags):
            q = cv2.resize(q, (420, 236))
            cv2.putText(q, tg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            small.append(q)
        save_img(os.path.join(OUT, "cmp_%s_%s" % (tag, nm)), np.hstack(small))

with open(os.path.join(OUT, "route_compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["subset", "name", "in_psnr", "in_ssim", "r1_psnr", "r1_ssim", "r2_psnr", "r2_ssim"])
    w.writerows(rows)

a = np.array([[r[2], r[4], r[6]] for r in rows if r[0] == "weak"])
b = np.array([[r[2], r[4], r[6]] for r in rows if r[0] == "strong"])
print("弱平均  输入=%.2f 路线1=%.2f 路线2=%.2f" % tuple(a.mean(axis=0)))
print("强平均  输入=%.2f 路线1=%.2f 路线2=%.2f" % tuple(b.mean(axis=0)))
print("ROUTE COMPARE DONE", flush=True)
