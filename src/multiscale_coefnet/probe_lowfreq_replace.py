# -*- coding: utf-8 -*-
"""
方案 P7：保留结构，替换低频亮度与颜色（用户提出的思路）

用户想法：
  "反射区内部还能看到真值的信息（边缘、纹理都在），
   所以把反射区附近的颜色/灰度传播进去，草地的用旁边的草色，
   阴影的用旁边的阴影色，并保证边界光滑过渡。"

对应到图像处理，这是"掩码感知的低频替换"：

  O' = O − low(O) + low_ref

  其中 low_ref 是"只用非反射区像素"算出来的低频场（归一化卷积）：
      low_ref = blur(I · w) / blur(w),   w = 1 − mask

  效果：
    · O 的高频（边缘、纹理）全部保留 → 反射区内的结构不丢
    · O 的低频（亮度基准）换成周围无反射区的水平 → 灰块被抹平
    · low_ref 本身平滑 → 边界自然过渡，不会出现硬边

逐通道做（RGB），所以颜色也一起传播。

风险：如果反射区本来就应该比周围暗（例如此处真实有阴影/物体），
      会被错误提亮。这需要实测判断。

测：
  P7a 归一化卷积（sigma 扫描）
  P7b 归一化卷积 + 泊松融合（更强的无缝约束）
  P7c 只在 Lab 的 L 通道做（不传播颜色，作对照）

结论写入 结果/审计/lowfreq_replace.txt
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
SIGMAS = [30, 50, 80, 120]


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def infer_R(net, I):
    If = I.astype(np.float32)
    gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
    return R


def norm_conv(img_f32, w, sigma):
    """归一化卷积：只用权重 w 的像素算低频"""
    num = np.stack([cv2.GaussianBlur(img_f32[:, :, c] * w, (0, 0), sigma) for c in range(3)], axis=2)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    den = np.maximum(den, 1e-3)
    return num / den[:, :, None]


def lowfreq_replace(O, I, R, sigma, thr=1.5):
    """核心：O 的高频 + 周围无反射区的低频"""
    Of = O.astype(np.float32)
    If = I.astype(np.float32)
    mask = (R > thr).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 4)          # 软边界
    w_out = 1.0 - mask                                 # 非反射区权重

    low_O = np.stack([cv2.GaussianBlur(Of[:, :, c], (0, 0), sigma) for c in range(3)], axis=2)
    low_ref = norm_conv(Of, w_out, sigma)              # 周围无反射区的低频

    # 只在反射区内替换低频；区外保持原样（避免影响好图）
    out = Of - mask[:, :, None] * (low_O - low_ref)
    return np.clip(out, 0, 255)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "lowfreq_replace.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("方案 P7：保留结构 + 替换低频（周围颜色/亮度传播）")
    P("=" * 80)

    # ---------- 训练集选 sigma ----------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(707)
    pick = rng.choice(len(tf), size=60, replace=False)
    tr = {s: [] for s in SIGMAS}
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
        R = infer_R(net, I)
        O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
        p0 = psnr(O.astype(np.uint8), T)
        for sg in SIGMAS:
            out = lowfreq_replace(O, I, R, sg)
            tr[sg].append(psnr(out.astype(np.uint8), T) - p0)

    P("\n训练集增益（选 sigma）：")
    best, best_g = None, -9e9
    for sg in SIGMAS:
        g = float(np.mean(tr[sg]))
        P(f"  sigma={sg:3d}: {g:+.4f} dB")
        if g > best_g:
            best_g, best = g, sg
    P(f"  → 选出 sigma={best}（{best_g:+.4f}）")

    # ---------- val ----------
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l = [], []
    res = {s: [] for s in SIGMAS}

    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            R = infer_R(net, I)
            O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(Ic, Tc))
            v3_l.append(psnr(O[CROP:-CROP, CROP:-CROP], Tc))
            for sg in SIGMAS:
                out = lowfreq_replace(O, I, R, sg)
                res[sg].append(psnr(out[CROP:-CROP, CROP:-CROP], Tc))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    v3a = np.array(v3_l)
    strong = base < 24

    P(f"\n{'=' * 74}")
    P(f"{'方案':30s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'变差':>6s}")
    P("-" * 74)
    P(f"{'输入基线':30s} {base.mean():9.3f} {'—':>9s} {'—':>9s} {'—':>6s}")
    P(f"{'v3 原样':30s} {v3a.mean():9.3f} {(v3a - base).mean():+9.3f} "
      f"{(v3a - base)[strong].mean():+9.3f} {int(((v3a - base) < -0.1).sum()):6d}")
    for sg in SIGMAS:
        a = np.array(res[sg])
        d = a - base
        P(f"{'P7 低频替换 sigma=' + str(sg):30s} {a.mean():9.3f} {d.mean():+9.3f} "
          f"{d[strong].mean():+9.3f} {int((d < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()