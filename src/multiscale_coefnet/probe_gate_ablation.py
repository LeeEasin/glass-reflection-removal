# 探针63：CNN 开关到底有没有判断力？——和"随机开""永不开""永远开""oracle"同表
# 关键对比：在同样的开启比例下，我们的开关是否显著优于随机开启
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
from tools import read_img, calc_psnr
from pipeline_v3 import gate_prob, dehaze

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\gate_ablation.txt"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计\gate_ablation.npz"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


names = sorted(os.listdir(BL))
P, D = [], []
for i, nm in enumerate(names):
    I = read_img(os.path.join(BL, nm))
    T = read_img(os.path.join(GT, nm))
    p, tau = gate_prob(I)
    J, _ = dehaze(I)
    d = calc_psnr(J, T) - calc_psnr(I, T)     # 强制去雾带来的 ΔPSNR
    P.append(p)
    D.append(d)
    if (i + 1) % 30 == 0:
        log("已处理 %d/%d（当前平均 Δ=%.2f）" % (i + 1, len(names), np.mean(D)))
P = np.array(P)
D = np.array(D)
np.savez(OUT, P=P, D=D, names=np.array(names))

log("")
log("强制去雾的 ΔPSNR：均值 %.2f 中位 %.2f，有益(>0.2) %d 张，有害(<-0.2) %d 张"
    % (D.mean(), np.median(D), int((D > 0.2).sum()), int((D < -0.2).sum())))
log("%-22s %-10s %-10s %-10s" % ("策略", "开启张数", "平均Δ", "每千张净收益"))
log("%-22s %-10d %-10.2f %-10.1f" % ("永不开(输入基线)", 0, 0.0, 0.0))
log("%-22s %-10d %-10.2f %-10.1f" % ("永远开", len(D), D.mean(), D.mean() * 1000))
log("%-22s %-10d %-10.2f %-10.1f" % ("oracle(只开有益图)", int((D > 0).sum()),
                                     np.maximum(D, 0).mean(), np.maximum(D, 0).mean() * 1000))

for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
    sel = P > tau
    k = int(sel.sum())
    gain_gate = float(D[sel].mean()) if k else 0.0
    # 随机开同样的张数（模拟 500 次取均值）
    rng = np.random.RandomState(0)
    rg = []
    for _ in range(500):
        idx = rng.choice(len(D), max(k, 1), replace=False)
        rg.append(D[idx].mean())
    rg = np.mean(rg)
    # 精确率：开启的图里真正有益的比例
    prec = float((D[sel] > 0.2).mean()) if k else 0.0
    rec = float((D[sel] > 0.2).sum() / max((D > 0.2).sum(), 1))
    log("%-22s %-10d %-10.2f %-10.1f   （随机同比例 %.2f；精确率 %.2f 召回 %.2f）"
        % ("开关 τ=%.2f" % tau, k, gain_gate, gain_gate * 1000, rg, prec, rec))
logf.close()
