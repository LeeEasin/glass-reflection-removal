# 第二步：把路线2的"分离结果"当掩膜，与路线1逐像素融合（比硬路由更细）
# 思路：route2 的 L2 层告诉我们"哪里有反射"（面纱/鬼影都躺在里面），
#   但它整体过平滑；route1 保真但擦不掉。
#   融合：w = clip((blur(|L2|) - t)/t, 0, 1)；T = w*L1 + (1-w)*route1
#   弱图 L2 只是纹理噪声 -> w≈0 -> 保持 route1；面纱/鬼影区 w→1 -> 用 route2 的干净层
# 同时对照硬路由版：e2=mean|L2| > tau2 则整图用 L1，否则 route1（tau2 在训练集标定）
#
# 公平性警告（第二十一轮复核）：L1 被夹在 [0,I] 且系统性偏暗，raw 的 L2=I−L1 里混着
#   "全局亮度亏损"，|L2| 在非反射区也很大，w/e2 会被亮度而不是反射触发。
#   给 L1 做均值/仿射补偿后（结果/审计/fuse_fair.txt），e2 从 0.08~0.15 掉到 0.003~0.006，
#   远低于 t=0.03 与 tau2=0.2395 → 融合退化为 route1、硬路由恒不触发。
#   因此本脚本的 raw 数字不能当作"路线1+2 融合"的公平结论。
# ----------------------------------------------------------------------------
# 函数说明：
#   route1(I)        路线1 主干：解析门控自适应 L0 + 修复三步。
#   fuse(I, t=0.03)  逐像素融合：w=clip((blur(|L2|)-t)/t,0,1)，
#                    T = w*L1 + (1-w)*route1；返回 (uint8 结果, 权重图 m)。
#   calib_tau2(n)    在训练集上标定硬路由阈值 tau2（e2>tau2 时整图换 L1）。
# 输出：打印 weak/strong 子集三档 PSNR，并把拼图存到 结果/路线对比/fuse_*.png。
# 注意：顶部 LAM=800、THR=0.02 是探针扫描后选定的配置；
#   文件头“公平性警告”说明 raw 数字受 L1 偏暗影响，不能当作公平融合结论。
# ----------------------------------------------------------------------------
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from relsmo import relsmo

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
TRB = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TRG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线对比"

# 扫描后填进来的最优配置（探针25：lam800/thr0.02 弱集误归最少且面纱增益鲁棒）
LAM = 800.0
THR = 0.02


# 路线1：make_M → 自适应 L0(lam=0.001, gate=0.05, eps_pix=0.1) → xiufu，返回 uint8 结果。
def route1(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    return xiufu(s2, M)


# 逐像素融合：用 route2 的反射层 L2 幅值（4px 高斯平滑）线性拉伸成权重 w，在 L1 与 route1 间加权；返回 (uint8 融合图, 平滑后的幅值图 m)。
def fuse(I, t=0.03):
    R1 = route1(I).astype(np.float64)
    L1, L2 = relsmo(I, lam=LAM, thr=THR)
    m = np.abs(L2.astype(np.float64)).mean(axis=2) / 255.0
    m = cv2.GaussianBlur(m, (0, 0), 4.0)
    w = np.clip((m - t) / t, 0, 1)[:, :, None]
    T = w * L1.astype(np.float64) + (1 - w) * R1
    return np.clip(T, 0, 255).astype(np.uint8), m


# 硬路由阈值标定：训练集抽 n 张，算 e2=mean|L2|/255 与真值能量 e_gt（上四分位为正类），在 e2 的 50~95 分位候选里选准确率最高者；返回 (tau2, 准确率)。
def calib_tau2(n=200):
    # 硬路由阈值：训练集上 e2=mean|L2| 对标真值分组（上四分位=有面纱组）
    # 注意：正类只占 25%，"全预测负类"的准确率就是 75%；实测 0.73 低于它，
    #       说明该阈值没有判别力。且训练/val 反射强度分布不同，tau2 迁移不到 val
    #       （val 全部 e2≤0.151 < tau2=0.2395 → 硬路由恒不触发，等于 route1）。
    import random
    random.seed(0)
    names = sorted(os.listdir(TRB))
    random.shuffle(names)
    eg, e2 = [], []
    for nm in names[:n]:
        I = read_img(os.path.join(TRB, nm))
        T = read_img(os.path.join(TRG, nm))
        R = I.astype(np.float32) / 255 - T.astype(np.float32) / 255
        eg.append(np.abs(cv2.GaussianBlur(R, (0, 0), 16.0)).mean())
        _, L2 = relsmo(I, lam=LAM, thr=THR)
        e2.append(np.abs(L2.astype(np.float32) / 255).mean())
    eg, e2 = np.array(eg), np.array(e2)
    lab = eg > np.percentile(eg, 75)
    cands = np.percentile(e2, np.arange(50, 96, 5))
    accs = [((e2 > c) == lab).mean() for c in cands]
    return float(cands[int(np.argmax(accs))]), max(accs)


if __name__ == "__main__":
    tau2, acc = calib_tau2(n=60)   # 60张足够定阈值（relsmo约10s/张，200张太慢）
    print("硬路由 tau2=%.4f 标定准确率=%.2f" % (tau2, acc), flush=True)
    names = sorted(os.listdir(BL))
    energy = []
    for nm in names:
        I = read_img(os.path.join(BL, nm)).astype(np.float64)
        T = read_img(os.path.join(GT, nm)).astype(np.float64)
        energy.append((np.abs(I - T).mean(), nm))
    energy.sort(reverse=True)
    subs = [("weak", names[:6]), ("strong", [nm for _, nm in energy[:6]])]
    for tag, sub in subs:
        acc_r = {"in": [], "r1": [], "fuse": [], "hard": []}
        for nm in sub:
            I = read_img(os.path.join(BL, nm))
            T = read_img(os.path.join(GT, nm))
            R1 = route1(I)
            F, m = fuse(I)
            L1, L2 = relsmo(I, lam=LAM, thr=THR)
            e2 = float(np.abs(L2.astype(np.float32) / 255).mean())
            H = L1 if e2 > tau2 else R1
            acc_r["in"].append(calc_psnr(I, T))
            acc_r["r1"].append(calc_psnr(R1, T))
            acc_r["fuse"].append(calc_psnr(F, T))
            acc_r["hard"].append(calc_psnr(H, T))
            print("%s %s 输入=%.2f r1=%.2f 融合=%.2f 硬路由=%.2f (e2=%.3f)" %
                  (tag, nm, acc_r["in"][-1], acc_r["r1"][-1], acc_r["fuse"][-1],
                   acc_r["hard"][-1], e2), flush=True)
            if nm == sub[0]:
                panels = [I, R1, F, H, T]
                tags = ["input", "route1", "fuse", "hard", "gt"]
                small = []
                for q, tg in zip(panels, tags):
                    q = cv2.resize(q, (360, 203))
                    cv2.putText(q, tg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    small.append(q)
                save_img(os.path.join(OUT, "fuse_%s_%s" % (tag, nm)), np.hstack(small))
        a = {k: np.mean(v) for k, v in acc_r.items()}
        print("%s 平均 输入=%.2f r1=%.2f 融合=%.2f 硬路由=%.2f" %
              (tag, a["in"], a["r1"], a["fuse"], a["hard"]), flush=True)
    print("FUSE DONE", flush=True)
