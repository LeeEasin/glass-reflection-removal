# -*- coding: utf-8 -*-
"""
方案 P6b：对比度恢复 + 图级门控

P6 实测：强档 +5.194 → +5.439（有效），但全量 31.511 → 31.223（弱图被误伤）。
本实验用 R̂ 的强度决定"这张图要不要做对比度恢复"，阈值在训练集上定。

门控量：R̂ 的 95 分位（反映最强反射处有多强）
  若 > 阈值 → 应用对比度恢复（λ=0.5）
  否则       → 保持 v3 原样

结论写入 结果/审计/contrast_gate.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)
from probe_contrast_restore import contrast_restore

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


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "contrast_gate.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("方案 P6b：对比度恢复 + 图级门控（R̂ 的 95 分位）")
    P("=" * 78)

    # 训练集：统计门控量的分布
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(606)
    pick = rng.choice(len(tf), size=150, replace=False)
    tr_p95 = []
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
        R = infer(net, I)
        tr_p95.append(float(np.percentile(R, 95)))
    tr_p95 = np.array(tr_p95)
    P(f"\n训练集 R̂ 95分位：均值 {tr_p95.mean():.1f}，"
      f"分位 25% {np.percentile(tr_p95, 25):.1f} / 50% {np.percentile(tr_p95, 50):.1f} / "
      f"75% {np.percentile(tr_p95, 75):.1f}")

    THRS = [3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0]

    # val
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l, p95_v = [], [], []
    full_l = []
    with torch.no_grad():
        for i, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            R = infer(net, I)
            If = I.astype(np.float32)
            O = np.clip(If - R[:, :, None], 0, 255)
            O2 = contrast_restore(O, R, 0.5, 21)

            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(Ic, Tc))
            v3_l.append(psnr(O[CROP:-CROP, CROP:-CROP], Tc))
            full_l.append(psnr(O2[CROP:-CROP, CROP:-CROP], Tc))
            p95_v.append(float(np.percentile(R, 95)))
            if (i + 1) % 60 == 0:
                P(f"  验证 {i + 1}/{len(vf)} …")

    base = np.array(base_l)
    v3a = np.array(v3_l)
    full = np.array(full_l)
    p95 = np.array(p95_v)
    strong = base < 24

    P(f"\n{'=' * 70}")
    P(f"{'方案':30s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'弱档':>9s} {'变差':>6s}")
    P("-" * 76)
    for nm, arr in [("输入基线", base), ("v3 原样", v3a), ("v3 + 全量对比度恢复", full)]:
        d = arr - base if nm != "输入基线" else np.zeros_like(arr)
        P(f"{nm:30s} {arr.mean():9.3f} {d.mean():+9.3f} {d[strong].mean():+9.3f} "
          f"{d[~strong].mean():+9.3f} {int((d < -0.1).sum()) if nm != '输入基线' else 0:6d}")

    P(f"\n【门控：R̂ 95分位 > 阈值才应用对比度恢复】")
    P(f"{'阈值':>6s} {'选中':>5s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'弱档':>9s} {'变差':>6s}")
    P("-" * 66)
    best_th, best_g = None, -9e9
    for th in THRS:
        sel = p95 > th
        out = np.where(sel, full, v3a)
        d = out - base
        P(f"{th:6.1f} {int(sel.sum()):5d} {out.mean():9.3f} {d.mean():+9.3f} "
          f"{d[strong].mean():+9.3f} {d[~strong].mean():+9.3f} {int((d < -0.1).sum()):6d}")
        if out.mean() > best_g:
            best_g, best_th = out.mean(), th

    P(f"\n最佳阈值 {best_th}，PSNR {best_g:.3f}（v3 为 {v3a.mean():.3f}）")
    log.close()


if __name__ == "__main__":
    main()