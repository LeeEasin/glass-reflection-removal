# 探针62：v3（去雾式去面纱 + CNN 开关）在 12 图 / val_300 / Real20 上的结果
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr, calc_ssim
from pipeline_v2 import restore_v2
from pipeline_v3 import restore_v3, gate_prob, dehaze

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
RBL = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\blended"
RGT = r"D:\数字图像处理大作业\反射去除\src\未交付\RAGNet\RAGNet-master\testsets\real20\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线4暗通道"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\pipeline_v3_eval.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def kappa(O, I, T):
    D = I.astype(np.float32) - T.astype(np.float32)
    d = O.astype(np.float32) - T.astype(np.float32)
    return float((d * D).sum() / ((D * D).sum() + 1e-9))


def dE(O, T):
    a = cv2.cvtColor(O, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(T, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.mean(np.sqrt(((a - b) ** 2).sum(axis=2))))


def run_set(tag, bl, gt, names, det=False):
    acc = {"输入": [], "v2": [], "v3自动": []}
    kk = {"输入": [], "v2": [], "v3自动": []}
    ee = {"输入": [], "v2": [], "v3自动": []}
    sel = []
    for nm in names:
        I = read_img(os.path.join(bl, nm))
        T = read_img(os.path.join(gt, nm))
        if I.shape != T.shape:
            T = cv2.resize(T, (I.shape[1], I.shape[0]))
        o2 = restore_v2(I)["restored"]
        o3 = restore_v3(I)
        for k, O in [("输入", I), ("v2", o2), ("v3自动", o3["restored"])]:
            acc[k].append(calc_psnr(O, T))
            kk[k].append(kappa(O, I, T))
            ee[k].append(dE(O, T))
        if det:
            p, tau = gate_prob(I)
            sel.append((p > tau, calc_psnr(o3["restored"], T) - calc_psnr(I, T), nm, p))
    log("---------- %s (n=%d) ----------" % (tag, len(names)))
    log("%-8s %-8s %-8s %-8s" % ("方法", "PSNR", "κ", "ΔE"))
    for k in ["输入", "v2", "v3自动"]:
        log("%-8s %-8.2f %-8.3f %-8.2f" % (k, np.mean(acc[k]), np.mean(kk[k]), np.mean(ee[k])))
    if det:
        on = [s for s in sel if s[0]]
        log("  开关选中 %d/%d 张，选中部分平均 ΔPSNR %+.2f，未选中部分 %+.2f"
            % (len(on), len(sel),
               np.mean([s[1] for s in on]) if on else 0.0,
               np.mean([s[1] for s in sel if not s[0]]) if len(sel) - len(on) else 0.0))
        for s in sel:
            if s[0]:
                log("    触发: %-13s p=%.2f Δ=%+.2f" % (s[2], s[3], s[1]))


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float32)
    T = read_img(os.path.join(GT, nm)).astype(np.float32)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
strong = [nm for _, nm in en[:6]]
weak = names[:6]

run_set("弱6", BL, GT, weak, det=True)
run_set("强6", BL, GT, strong, det=True)
run_set("val_300 全量", BL, GT, names)
run_set("Real20", RBL, RGT, sorted(os.listdir(RBL)))

# 放大对比图
rows = []
for nm, crop in [("val_0062.jpg", (64, 736)), ("val_0064.jpg", (736, 736))]:
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    o2 = restore_v2(I)["restored"]
    o3 = restore_v3(I)
    y, x = crop
    S = 256
    small = []
    for q, tg in [(I, "input %.1f" % calc_psnr(I, T)), (o2, "v2 %.1f" % calc_psnr(o2, T)),
                  (o3["restored"], "v3 %.1f" % calc_psnr(o3["restored"], T)), (T, "GT")]:
        q = q[y:y + S, x:x + S].copy()
        cv2.putText(q, tg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        small.append(q)
    rows.append(np.hstack(small))
save_img(os.path.join(OUT, "v3_zoom.png"), np.vstack(rows))
log("SAVED " + os.path.join(OUT, "v3_zoom.png"))
logf.close()
