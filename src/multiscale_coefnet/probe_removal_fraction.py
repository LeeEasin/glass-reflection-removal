# 探针45：用"反射残余比例 κ"直接量化"肉眼可见的反射被去掉了多少"
# κ = <O−T, I−T> / ||I−T||²
#   κ=1  -> 一点没动（与输入完全一样，肉眼看不出变化）
#   κ=0  -> 真实反射差异被减干净
#   κ<0  -> 减过头/减反了（色调崩坏）
# 另配两个不依赖权重下载的感知量：Lab ΔE（颜色偏差）、梯度相关（结构保真）
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr
from pipeline_entry import process
from route4_dcp import veil_estimate, dcp_remove_learned

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\removal_fraction.txt"
logf = open(LOG, "w", encoding="utf-8")
METHODS = ["input", "保守交付", "路线4", "路线4-oracle", "激进档"]


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def apply_alpha(I, V, al):
    return np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)


def oracle_alpha(I, T, V):
    best = (-99, 0.0)
    for al in np.arange(0.0, 1.01, 0.1):
        p = calc_psnr(apply_alpha(I, V, al), T)
        if p > best[0]:
            best = (p, float(al))
    return best[1]


def delta_e(O, T):
    # Lab 空间平均色差（近似人眼色差）
    a = cv2.cvtColor(O, cv2.COLOR_BGR2Lab).astype(np.float32)
    b = cv2.cvtColor(T, cv2.COLOR_BGR2Lab).astype(np.float32)
    return float(np.mean(np.sqrt(((a - b) ** 2).sum(axis=2))))


def grad_corr(O, T):
    # 梯度方向/幅值的一致性，衡量结构有没有被破坏
    def gm(x):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return np.sqrt(gx * gx + gy * gy).ravel()
    return float(np.corrcoef(gm(O), gm(T))[0, 1])


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]
weak = names[:6]

for tag, sub in [("弱6", weak), ("强6", strong)]:
    log("========== %s ==========" % tag)
    log("%-12s %-7s %-7s %-7s %-7s %-7s" % ("方法", "PSNR↑", "κ残余↓", "ΔE↓", "梯度相关↑", "逐图κ(强)"))
    acc = {m: {k: [] for k in ["psnr", "kappa", "de", "gc"]} for m in METHODS}
    kappa_each = {m: [] for m in METHODS}
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        V = veil_estimate(I, 15, 5.0, 8.0)
        outs = {
            "input": I,
            "保守交付": process(I, 0.0)["restored"],
            "路线4": dcp_remove_learned(I)[0],
            "路线4-oracle": apply_alpha(I, V, oracle_alpha(I, T, V)),
            "激进档": process(I, 1.0)["restored"],
        }
        D = I.astype(np.float32) - T.astype(np.float32)      # 真实"反射差异"
        denom = float((D * D).sum()) + 1e-9
        for k, O in outs.items():
            d = O.astype(np.float32) - T.astype(np.float32)
            acc[k]["psnr"].append(calc_psnr(O, T))
            acc[k]["kappa"].append(float((d * D).sum()) / denom)
            acc[k]["de"].append(delta_e(O, T))
            acc[k]["gc"].append(grad_corr(O, T))
            if tag == "强6":
                kappa_each[k].append(float((d * D).sum()) / denom)
    for k in METHODS:
        log("%-12s %-7.2f %-7.2f %-7.2f %-7.3f  %s"
            % (k, np.mean(acc[k]["psnr"]), np.mean(acc[k]["kappa"]),
               np.mean(acc[k]["de"]), np.mean(acc[k]["gc"]),
               " ".join("%.2f" % x for x in kappa_each[k]) if tag == "强6" else ""))
logf.close()
