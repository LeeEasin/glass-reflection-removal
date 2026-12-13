# 路线4 总评测：输入 | 路线1(交付) | 路线4(暗通道+学习剂量) | 路线4(暗通道+oracle剂量) | 真值
# 同时跑 12 图（弱6+强6）、val_300 全量、Real20
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, calc_psnr, calc_ssim, save_img
from pipeline_entry import process
from route4_dcp import veil_estimate, dcp_remove_learned, predict_alpha

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
RBL = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\blended"
RGT = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = os.path.join(r"D:\数字图像处理大作业\反射去除\结果\审计", "route4_eval.txt")
os.makedirs(OUT, exist_ok=True)
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def oracle_alpha(I, T, V):
    best = (-99, 0.0)
    for al in np.arange(0.0, 1.01, 0.1):
        R = np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)
        p = calc_psnr(R, T)
        if p > best[0]:
            best = (p, float(al))
    return best


def apply_alpha(I, V, al):
    return np.clip(I.astype(np.float32) - al * V[:, :, None], 0, 255).astype(np.uint8)


def eval_set(tag, bl, gt, names, with_route1=True, verbose=False):
    r = {k: [] for k in ["in", "r1", "r4", "r4o"]}
    alphas = []
    for nm in names:
        I = read_img(os.path.join(bl, nm))
        T = read_img(os.path.join(gt, nm))
        if I.shape != T.shape:
            T = cv2.resize(T, (I.shape[1], I.shape[0]))
        V = veil_estimate(I, 15, 5.0, 8.0)
        R4, _, al = dcp_remove_learned(I)
        _, alo = oracle_alpha(I, T, V)
        R4o = apply_alpha(I, V, alo)
        r["in"].append(calc_psnr(I, T))
        r["r4"].append(calc_psnr(R4, T))
        r["r4o"].append(calc_psnr(R4o, T))
        if with_route1:
            r["r1"].append(calc_psnr(process(I, 0.0)["restored"], T))
        alphas.append(al)
        if verbose:
            log("  %-12s 输入%.2f 路线4%.2f(α=%.2f) 路线4oracle%.2f(α*=%.2f)"
                % (nm, r["in"][-1], r["r4"][-1], al, r["r4o"][-1], alo))
    log("[%s] n=%d  输入 %.2f  路线1 %.2f  路线4(学习剂量) %.2f  路线4(oracle剂量) %.2f  平均α=%.2f"
        % (tag, len(names), np.mean(r["in"]),
           np.mean(r["r1"]) if with_route1 else float("nan"),
           np.mean(r["r4"]), np.mean(r["r4o"]), np.mean(alphas)))
    return r


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]
weak = names[:6]

log("========== A. 12 图（弱6+强6） ==========")
eval_set("弱6", BL, GT, weak, verbose=True)
eval_set("强6", BL, GT, strong, verbose=True)

log("")
log("========== B. val_300 全量 ==========")
eval_set("val_300", BL, GT, names, with_route1=False)

log("")
log("========== C. Real20 ==========")
eval_set("Real20", RBL, RGT, sorted(os.listdir(RBL)), with_route1=False)

# ---- 可视化：4 行案例 ----
cases = [("val_0001.jpg", "弱·天空鬼影"), ("val_0006.jpg", "弱·室内"),
         ("val_0064.jpg", "强·面纱斜带"), ("val_0062.jpg", "强·面纱（暗通道最优例）")]
rows = []
for nm, desc in cases:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    R1 = process(I, 0.0)["restored"]
    V = veil_estimate(I, 15, 5.0, 8.0)
    R4, _, al = dcp_remove_learned(I)
    _, alo = oracle_alpha(I, T, V)
    R4o = apply_alpha(I, V, alo)
    panels = [I, R1, R4, R4o, T]
    labels = ["input %.1f" % calc_psnr(I, T), "route1 %.1f" % calc_psnr(R1, T),
              "route4 %.1f (α=%.2f)" % (calc_psnr(R4, T), al),
              "route4oracle %.1f (α=%.2f)" % (calc_psnr(R4o, T), alo), "GT"]
    small = []
    for q, lb in zip(panels, labels):
        q = cv2.resize(q, (372, 209))
        cv2.putText(q, lb, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        small.append(q)
    stripe = np.hstack(small)
    cv2.putText(stripe, desc, (8, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    rows.append(stripe)
save_img(os.path.join(OUT, "route4_compare.png"), np.vstack(rows))
log("SAVED " + os.path.join(OUT, "route4_compare.png"))
logf.close()
