# -*- coding: utf-8 -*-
"""
诊断：乙方案 v2 在弱图上过度处理（61 张变差），能否用"该不该动"的门控救回来？

做法：对每张图计算预测反射层 R̂ 的强度指标（均值 / 最大值），
若低于阈值就输出原图。阈值在训练集上定，不在 val 上调。

  G0 不动门控（当前 v2）
  G1 按 R̂ 均值门控
  G2 按 R̂ 95 分位门控

结论写入 结果/审计/coefnet_v2_gate.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v2_train import CoefNetV2, DEV, imread_cn, multiscale_basis, build_reflection

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v2.pth"
CROP = 4


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def infer(net, I):
    If = I.astype(np.float32)
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        c = net(X)
        R = build_reflection(c, Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
    return R


def main():
    net = CoefNetV2().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "coefnet_v2_gate.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("乙方案 v2 的门控诊断：弱图过度处理能否用'该不该动'救回")
    P("=" * 78)

    # ---------- 先在训练集抽样上确定阈值 ----------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(101)
    pick = rng.choice(len(tf), size=200, replace=False)
    tr_stat = []
    for i in pick:
        f = tf[i]
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        h, w = I.shape[:2]
        s = 512
        if h < s or w < s:
            continue
        y, x = np.random.randint(0, h - s + 1), np.random.randint(0, w - s + 1)
        I = I[y:y + s, x:x + s]
        T = T[y:y + s, x:x + s]
        R = infer(net, I)
        need = float(np.abs(I.astype(np.float32) - T.astype(np.float32)).mean())
        tr_stat.append((float(R.mean()), float(np.percentile(R, 95)), need))
    tr = np.array(tr_stat)
    P(f"\n训练集抽样 {len(tr)} 张")
    P(f"  R̂ 均值: {tr[:, 0].mean():.2f} ± {tr[:, 0].std():.2f}")
    P(f"  R̂ 95分位: {tr[:, 1].mean():.2f} ± {tr[:, 1].std():.2f}")

    # 训练集上：真实需要处理的图（mean|I-T| > 3）与不需要的图，R̂ 均值分布
    need = tr[:, 2] > 3.0
    P(f"  训练集里 mean|I-T|>3 的图占 {need.mean() * 100:.0f}%，"
      f"其 R̂ 均值 {tr[need, 0].mean():.2f}；其余 {tr[~need, 0].mean():.2f}")

    # ---------- val 评测 ----------
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, out_full, out_m, out_p = [], [], [], []
    stat_v = []
    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            R = infer(net, I)
            O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Oc = O[CROP:-CROP, CROP:-CROP].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(float(((Ic - Tc) ** 2).sum()), n))
            out_full.append(psnr(float(((Oc - Tc) ** 2).sum()), n))
            stat_v.append((float(R.mean()), float(np.percentile(R, 95))))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    full = np.array(out_full)
    sv = np.array(stat_v)
    strong = base < 24

    P(f"\n无门控（v2 原样）：增益 {(full - base).mean():+.3f} dB，"
      f"变差 {int(((full - base) < -0.1).sum())} 张")

    for name, col in [("R̂ 均值", 0), ("R̂ 95分位", 1)]:
        P(f"\n【按 {name} 门控】阈值取训练集该指标的 20%/30%/40% 分位")
        P(f"{'阈值':>7s} {'保留张数':>8s} {'全量增益':>10s} {'强档':>9s} {'弱档':>9s} {'变差':>6s}")
        P("-" * 54)
        for q in (0.2, 0.3, 0.4):
            th = float(np.percentile(tr[:, col], q * 100))
            sel = sv[:, col] > th
            g = np.where(sel, full - base, 0.0)
            P(f"{th:7.2f} {int(sel.sum()):8d} {g.mean():+10.3f} "
              f"{g[strong].mean():+9.3f} {g[~strong].mean():+9.3f} "
              f"{int((g < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()