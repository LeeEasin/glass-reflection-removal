# -*- coding: utf-8 -*-
"""
诊断：v3 输出里的"残余雾"能不能用传统方法检测出来？

用户反馈：处理后反射区仍是"较暗的雾块"。本质是 R̂ 减少了（诊断已知：
需要减 9.76、实际只减 6.52，差 3.24），残留的反射变成灰雾。

关键问题：这些残余雾在 v3 输出上是否"可见"（可被传统算子检测）？
  若能 → 可以做"检测残余雾 + 二次减除"的迭代方案
  若不能 → 只能加强网络或人工交互

测三件事：
  1. v3 输出的暗通道，在真实反射区与非反射区的差异（AUC）
  2. 残余反射强度 (T - O) 与暗通道的相关性
  3. 残余雾的"局部对比度"是否低于周围（雾的典型特征）

结论写入 结果/审计/residual_fog.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"


def auc_score(score, label):
    s = score.ravel().astype(np.float64)
    y = label.ravel().astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def dark_channel(g, k=15):
    return cv2.erode(g, np.ones((k, k), np.uint8))


def local_stats(g, k=15):
    mu = cv2.blur(g, (k, k))
    var = np.maximum(cv2.blur(g * g, (k, k)) - mu * mu, 0)
    return mu, np.sqrt(var)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "residual_fog.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("诊断：v3 输出的残余雾是否可被传统算子检测")
    P("=" * 80)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    auc_dark, auc_cstd, auc_cratio = [], [], []
    corr_dark, corr_ctr = [], []
    resid_strength = []

    with torch.no_grad():
        for f in vf:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
            O = np.clip(If - R[:, :, None], 0, 255)

            gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            og = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

            label = np.abs(gi - gt) > 8
            if label.sum() < 5000:
                continue

            # 1 暗通道可分性（在 v3 输出上算）
            dc = dark_channel(og, 15)
            auc_dark.append(auc_score(dc[::4, ::4], label[::4, ::4]))

            # 2 残余反射强度 vs 暗通道
            resid = gt - og                     # 正=输出偏暗(残余亮反射被减成了暗?) 
            resid_strength.append(float(np.abs(gt - og)[label].mean()))
            corr_dark.append(float(np.corrcoef(dc[label].ravel(), np.abs(gt - og)[label].ravel())[0, 1]))

            # 3 局部对比度：残余雾区域的对比度是否低于周围
            mu, sd = local_stats(og, 15)
            auc_cstd.append(auc_score(sd[::4, ::4], label[::4, ::4]))
            # 对比度相对周围（用大尺度均值做参考）
            sd_big, _ = local_stats(og, 61)
            cratio = sd / (sd_big + 1e-3)
            auc_cratio.append(auc_score(cratio[::4, ::4], label[::4, ::4]))
            corr_ctr.append(float(np.corrcoef(cratio[label].ravel(), np.abs(gt - og)[label].ravel())[0, 1]))

    P(f"\n有效样本 {len(auc_dark)} 张")
    P(f"\n【检测残余雾的可分性（AUC, 0.5=瞎猜, 0.8=可用）】")
    P(f"  暗通道(15×15)在 v3 输出上          : {np.mean(auc_dark):.3f} ± {np.std(auc_dark):.3f}")
    P(f"  局部标准差(15×15)                  : {np.mean(auc_cstd):.3f} ± {np.std(auc_cstd):.3f}")
    P(f"  相对对比度 std(15)/std(61)          : {np.mean(auc_cratio):.3f} ± {np.std(auc_cratio):.3f}")

    P(f"\n【与'残余误差'的相关性】")
    P(f"  暗通道 vs |T-O|        : {np.mean(corr_dark):+.3f}")
    P(f"  相对对比度 vs |T-O|    : {np.mean(corr_ctr):+.3f}")
    P(f"  反射区平均 |T-O|       : {np.mean(resid_strength):.2f} 灰阶")

    P("\n判读：")
    P("  AUC ≥ 0.8 → 残余雾可被传统算子稳定检测，可做'检测+二次减除'迭代")
    P("  AUC 0.6~0.8 → 弱可分，只能做温和的全局校正")
    P("  AUC ≈ 0.5 → 检测不了，必须靠更强网络或人工标注")

    log.close()


if __name__ == "__main__":
    main()