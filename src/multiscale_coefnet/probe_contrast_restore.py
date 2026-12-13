# -*- coding: utf-8 -*-
"""
方案 P6：局部对比度恢复（除法型，雾化模型）

物理依据：
  雾化模型 I = T·t + A(1-t)，t<1 时透射层对比度被压低
  校正应为 T = (I-A)/t + A，其中"除以 t"是恢复对比度的关键
  v3 只做了减法（减 R̂），所以亮度可能对了但对比度仍是"雾中"水平
  诊断证实：v3 输出对比度/真值 = 0.953，输入是 0.950，几乎没恢复

做法（全部传统运算）：
  1. 计算 O 的局部均值 μ 与局部标准差 σ（窗口 k）
  2. 用"非反射区"的 σ 水平作为参考 σ_ref
  3. 估计局部透射率 t = clip(σ / σ_ref, t_min, 1)
  4. 反射区内重建 O' = μ + (O - μ) / t^λ
  5. 只在 σ 偏低的区域生效（σ >= σ_ref 的地方 t=1，不动）

参数在训练集上选，不在 val 上调。
结论写入 结果/审计/contrast_restore.txt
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
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CROP = 4


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def infer(net, I):
    If = I.astype(np.float32)
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
    return R


def local_stats(g, k):
    mu = cv2.blur(g, (k, k))
    var = np.maximum(cv2.blur(g * g, (k, k)) - mu * mu, 0)
    return mu, np.sqrt(var)


def contrast_restore(O, R, lam, k=21, t_min=0.45):
    """
    局部对比度恢复。R 用于确定反射区（R > 阈值才处理）
    t = clip(sigma / sigma_ref, t_min, 1)，O' = mu + (O - mu) / t^lam
    """
    og = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, sd = local_stats(og, k)

    # 参考对比度：取全图 sigma 的高分位（无反射区通常纹理正常）
    sigma_ref = float(np.percentile(sd, 70))
    if sigma_ref < 1.0:
        return O

    t = np.clip(sd / sigma_ref, t_min, 1.0)
    # 只在反射区生效
    region = (R > 1.5).astype(np.float32)
    region = cv2.GaussianBlur(region, (0, 0), 5)      # 软边界，避免出现硬块
    t_eff = 1.0 - region * (1.0 - t ** lam)

    gain = 1.0 / np.maximum(t_eff, t_min)
    out = mu[:, :, None] + (O.astype(np.float32) - mu[:, :, None]) * gain[:, :, None]
    return np.clip(out, 0, 255)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "contrast_restore.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("方案 P6：局部对比度恢复（雾化模型的除法校正）")
    P("=" * 82)

    LAMS = [0.3, 0.5, 0.7, 0.9, 1.0]
    KS = [15, 21, 31]

    # ---------- 训练集选参 ----------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(505)
    pick = rng.choice(len(tf), size=60, replace=False)
    tr = {(k, l): [] for k in KS for l in LAMS}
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
        y0, x0 = np.random.randint(0, h - s + 1), np.random.randint(0, w - s + 1)
        I = I[y0:y0 + s, x0:x0 + s]
        T = T[y0:y0 + s, x0:x0 + s]
        R = infer(net, I)
        If = I.astype(np.float32)
        O = np.clip(If - R[:, :, None], 0, 255)
        p0 = psnr(O.astype(np.uint8), T)
        for k in KS:
            for l in LAMS:
                O2 = contrast_restore(O, R, l, k)
                tr[(k, l)].append(psnr(O2.astype(np.uint8), T) - p0)

    P("\n训练集增益（用于选参）：")
    best, best_g = None, -9e9
    for k in KS:
        row = []
        for l in LAMS:
            g = float(np.mean(tr[(k, l)]))
            row.append(f"λ={l}:{g:+.3f}")
            if g > best_g:
                best_g, best = g, (k, l)
        P(f"  k={k:2d}  " + "  ".join(row))
    P(f"  → 选出 k={best[0]}, λ={best[1]}（训练集 {best_g:+.4f}）")

    # ---------- val ----------
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l = [], []
    res = {(k, l): [] for k in KS for l in LAMS}

    with torch.no_grad():
        for i, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            R = infer(net, I)
            If = I.astype(np.float32)
            O = np.clip(If - R[:, :, None], 0, 255)
            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Oc = O[CROP:-CROP, CROP:-CROP]
            n = Ic.size
            base_l.append(psnr(Ic, Tc))
            v3_l.append(psnr(Oc, Tc))
            for k in KS:
                for l in LAMS:
                    O2 = contrast_restore(O, R, l, k)
                    res[(k, l)].append(psnr(O2[CROP:-CROP, CROP:-CROP], Tc))
            if (i + 1) % 60 == 0:
                P(f"  验证 {i + 1}/{len(vf)} …")

    base = np.array(base_l)
    v3a = np.array(v3_l)
    strong = base < 24

    P(f"\n{'=' * 76}")
    P("val_300 结果")
    P("=" * 76)
    P(f"{'方案':26s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'变差':>6s}")
    P("-" * 76)
    P(f"{'输入基线':26s} {base.mean():9.3f} {'—':>9s} {'—':>9s} {'—':>6s}")
    P(f"{'v3 原样':26s} {v3a.mean():9.3f} {(v3a - base).mean():+9.3f} "
      f"{(v3a - base)[strong].mean():+9.3f} {int(((v3a - base) < -0.1).sum()):6d}")
    for k in KS:
        for l in LAMS:
            a = np.array(res[(k, l)])
            d = a - base
            tag = f"P6 k={k},λ={l}"
            P(f"{tag:26s} {a.mean():9.3f} {d.mean():+9.3f} {d[strong].mean():+9.3f} "
              f"{int((d < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()