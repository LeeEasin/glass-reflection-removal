# 探针45：像素指标 vs 感知指标 的分歧有多大（回答"是算法问题还是指标问题"）
# 对弱6+强6 五种输出算：PSNR / SSIM（有参考）、LPIPS / DISTS（有参考但按感知）、NIQE（无参考，看"自然度"）
# 若 PSNR 说变差、而 LPIPS/DISTS/NIQE 说变好 => 分歧来自指标口径；若两者一起变差 => 算法真有问题
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import torch
import pyiqa
import cv2
from tools import read_img, calc_psnr, calc_ssim
from pipeline_entry import process
from route4_dcp import veil_estimate, dcp_remove_learned

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\perceptual_vs_psnr.txt"
logf = open(LOG, "w", encoding="utf-8")
dev = "cuda" if torch.cuda.is_available() else "cpu"
m_lpips = pyiqa.create_metric("lpips", device=dev)
m_dists = pyiqa.create_metric("dists", device=dev)
m_niqe = pyiqa.create_metric("niqe", device=dev)
METHODS = ["input", "保守交付", "路线4", "路线4-oracle", "激进档"]


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def to_t(img):
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)


def apply_alpha(I, V, al):
    return np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)


def oracle_alpha(I, T, V):
    best = (-99, 0.0)
    for al in np.arange(0.0, 1.01, 0.1):
        p = calc_psnr(apply_alpha(I, V, al), T)
        if p > best[0]:
            best = (p, float(al))
    return best[1]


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
    log("%-12s %-7s %-7s %-7s %-7s %-7s" % ("方法", "PSNR↑", "SSIM↑", "LPIPS↓", "DISTS↑", "NIQE↓"))
    acc = {k: {m: [] for m in METHODS} for k in ["psnr", "ssim", "lpips", "dists", "niqe"]}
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
        for k, O in outs.items():
            acc["psnr"][k].append(calc_psnr(O, T))
            acc["ssim"][k].append(calc_ssim(O, T))
            with torch.no_grad():
                acc["lpips"][k].append(float(m_lpips(to_t(O), to_t(T))))
                acc["dists"][k].append(float(m_dists(to_t(O), to_t(T))))
                acc["niqe"][k].append(float(m_niqe(to_t(O))))
    for k in METHODS:
        log("%-12s %-7.2f %-7.4f %-7.4f %-7.4f %-7.3f"
            % (k, np.mean(acc["psnr"][k]), np.mean(acc["ssim"][k]),
               np.mean(acc["lpips"][k]), np.mean(acc["dists"][k]),
               np.mean(acc["niqe"][k])))
logf.close()
