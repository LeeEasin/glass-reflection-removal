# 新版管线（v2）评测：输入 | 旧交付(路线1) | v2 固定剂量 | v2 CNN自动 | 真值
# 同时给出 PSNR / SSIM / 反射残余 κ / Lab ΔE，覆盖 12 图、val_300、Real20
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr, calc_ssim
from pipeline_entry import process
from pipeline_v2 import restore_v2
from route4_dcp import veil_estimate

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
RBL = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\blended"
RGT = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\pipeline_v2_eval.txt"
USE_CNN = len(sys.argv) > 1 and sys.argv[1] == "cnn"
logf = open(LOG, "w", encoding="utf-8")
METHODS = ["输入", "旧交付", "v2固定", "v2自动"] if USE_CNN else ["输入", "旧交付", "v2固定"]


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def kappa(O, I, T):
    D = I.astype(np.float32) - T.astype(np.float32)
    d = O.astype(np.float32) - T.astype(np.float32)
    return float((d * D).sum() / ((D * D).sum() + 1e-9))


def dE(O, T):
    a = cv2.cvtColor(O, cv2.COLOR_BGR2Lab).astype(np.float32)
    b = cv2.cvtColor(T, cv2.COLOR_BGR2Lab).astype(np.float32)
    return float(np.mean(np.sqrt(((a - b) ** 2).sum(axis=2))))


def run_set(tag, bl, gt, names, with_old=True):
    acc = {m: {"p": [], "s": [], "k": [], "d": []} for m in METHODS}
    for nm in names:
        I = read_img(os.path.join(bl, nm))
        T = read_img(os.path.join(gt, nm))
        if I.shape != T.shape:
            T = cv2.resize(T, (I.shape[1], I.shape[0]))
        outs = {"输入": I, "v2固定": restore_v2(I, dose=None, auto=False)["restored"]}
        if USE_CNN:
            outs["v2自动"] = restore_v2(I, dose=None, auto=True)["restored"]
        if with_old:
            outs["旧交付"] = process(I, 0.0)["restored"]
        for m in METHODS:
            if m not in outs:
                continue
            O = outs[m]
            acc[m]["p"].append(calc_psnr(O, T))
            acc[m]["s"].append(calc_ssim(O, T))
            acc[m]["k"].append(kappa(O, I, T))
            acc[m]["d"].append(dE(O, T))
    log("---------- %s (n=%d) ----------" % (tag, len(names)))
    log("%-8s %-8s %-8s %-8s %-8s" % ("方法", "PSNR", "SSIM", "κ", "ΔE"))
    for m in METHODS:
        if not acc[m]["p"]:
            continue
        log("%-8s %-8.2f %-8.4f %-8.3f %-8.2f"
            % (m, np.mean(acc[m]["p"]), np.mean(acc[m]["s"]),
               np.mean(acc[m]["k"]), np.mean(acc[m]["d"])))
    return acc


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]
weak = names[:6]

run_set("弱6", BL, GT, weak)
run_set("强6", BL, GT, strong)
run_set("val_300 全量", BL, GT, names, with_old=False)
run_set("Real20", RBL, RGT, sorted(os.listdir(RBL)), with_old=False)

# 可视化：4 案例 5 列
cases = [("val_0001.jpg", "弱·天空鬼影"), ("val_0006.jpg", "弱·室内"),
         ("val_0064.jpg", "强·面纱斜带"), ("val_0062.jpg", "强·反射团块")]
rows = []
for nm, desc in cases:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    panels = [I, restore_v2(I, dose=None, auto=False)["restored"]]
    tags = ["input %.1f" % calc_psnr(I, T), "v2 %.1f" % calc_psnr(panels[1], T)]
    if USE_CNN:
        A = restore_v2(I, dose=None, auto=True)
        panels.append(A["restored"])
        tags.append("v2auto %.1f" % calc_psnr(A["restored"], T))
    panels.append(T)
    tags.append("GT")
    small = []
    for q, tg in zip(panels, tags):
        q = cv2.resize(q, (360, 202))
        cv2.putText(q, tg, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        small.append(q)
    stripe = np.hstack(small)
    cv2.putText(stripe, desc, (8, 226), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    rows.append(stripe)
save_img(os.path.join(OUT, "pipeline_v2_compare.png"), np.vstack(rows))
log("SAVED " + os.path.join(OUT, "pipeline_v2_compare.png"))
logf.close()
