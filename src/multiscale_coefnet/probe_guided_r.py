# -*- coding: utf-8 -*-
"""
方案 P5：反射层 R̂ 的引导滤波平滑（消除边界硬边）

假设：用户看到的"深色块"不是亮度偏差，而是 R̂ 在反射区边界处过渡生硬，
      导致去反射后的区域和周围形成可见硬边。

做法：用引导滤波（以输入 I 为引导）平滑 R̂，然后重建 O = I - R̂'。
     引导滤波是边缘保持的，能抹掉 R̂ 的毛刺，但不跨越 I 的真实边缘。

同时做边界分析：测反射区边界处的梯度是否异常。

结论写入 结果/审计/guided_r.txt
"""
import os
import sys
import numpy as np
import cv2
import cv2.ximgproc as xg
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


def guided_R(I, R, r=16, eps=1e-3):
    """以输入灰度图为引导，平滑反射层"""
    guide = cv2.cvtColor(I.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    Rf = R.astype(np.float32)
    out = xg.guidedFilter(guide, Rf, r, eps * 255 * 255)
    return out


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "guided_r.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("方案 P5：反射层引导滤波平滑 + 边界异常分析")
    P("=" * 82)

    COMBOS = [(8, 1e-3), (16, 1e-3), (16, 1e-4), (32, 1e-3), (32, 1e-4), (48, 1e-4)]

    # ---------- 训练集选参数 ----------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(404)
    pick = rng.choice(len(tf), size=60, replace=False)
    tr = {c: [] for c in COMBOS}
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
        p0 = psnr(np.clip(If - R[:, :, None], 0, 255).astype(np.uint8), T)
        for (r_, e_) in COMBOS:
            R2 = guided_R(I, R, r_, e_)
            O2 = np.clip(If - R2[:, :, None], 0, 255).astype(np.uint8)
            tr[(r_, e_)].append(psnr(O2, T) - p0)

    P("\n训练集 60 张裁剪上的增益：")
    best_c, best_g = None, -9e9
    for c in COMBOS:
        g = float(np.mean(tr[c]))
        P(f"  r={c[0]:2d}, eps={c[1]:.0e}: {g:+.4f} dB")
        if g > best_g:
            best_g, best_c = g, c
    P(f"  → 训练集选出 r={best_c[0]}, eps={best_c[1]:.0e}（{best_g:+.4f}）")

    # ---------- val 验证 + 边界分析 ----------
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l = [], []
    res = {c: [] for c in COMBOS}
    grad_v3, grad_gt, grad_in = [], [], []

    with torch.no_grad():
        for k, f in enumerate(vf):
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

            # 边界分析：反射区边界处的梯度
            gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            m = (np.abs(gi - gt) > 8).astype(np.uint8)
            if m.sum() > 5000:
                edge = cv2.dilate(m, np.ones((5, 5), np.uint8)) - cv2.erode(m, np.ones((5, 5), np.uint8))
                eb = edge > 0
                if eb.sum() > 1000:
                    def gmag(g):
                        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
                        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
                        return np.sqrt(gx * gx + gy * gy)
                    og = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                    grad_v3.append(float(gmag(og)[eb].mean()))
                    grad_gt.append(float(gmag(gt)[eb].mean()))
                    grad_in.append(float(gmag(gi)[eb].mean()))

            for c in COMBOS:
                R2 = guided_R(I, R, c[0], c[1])
                O2 = np.clip(If - R2[:, :, None], 0, 255)
                res[c].append(psnr(O2[CROP:-CROP, CROP:-CROP], Tc))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    strong = base < 24

    P(f"\n【边界分析】反射区边界处的平均梯度：")
    if grad_v3:
        P(f"  输入 I  : {np.mean(grad_in):.2f}")
        P(f"  v3 输出 : {np.mean(grad_v3):.2f}")
        P(f"  真值 T  : {np.mean(grad_gt):.2f}")
        P(f"  → v3/真值 = {np.mean(grad_v3) / max(np.mean(grad_gt), 1e-6):.3f}"
          f"（>1 说明 v3 边界比真值更锐利=硬边）")

    P(f"\n{'=' * 74}")
    P("val_300 结果")
    P("=" * 74)
    P(f"{'方案':30s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'变差':>6s}")
    P("-" * 74)
    P(f"{'输入基线':30s} {base.mean():9.3f} {'—':>9s} {'—':>9s} {'—':>6s}")
    v3a = np.array(v3_l)
    P(f"{'v3 原样':30s} {v3a.mean():9.3f} {(v3a - base).mean():+9.3f} "
      f"{(v3a - base)[strong].mean():+9.3f} {int(((v3a - base) < -0.1).sum()):6d}")
    for c in COMBOS:
        a = np.array(res[c])
        d = a - base
        P(f"{f'P5 引导滤波 r={c[0]},eps={c[1]:.0e}':30s} {a.mean():9.3f} {d.mean():+9.3f} "
          f"{d[strong].mean():+9.3f} {int((d < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()