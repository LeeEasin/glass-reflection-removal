# -*- coding: utf-8 -*-
"""
探针 89：去雾视野天花板（回答"能不能用神经网络进一步解决"）

用户判断：现在的问题本质是"去雾 / 像素复原"。本探针把几条路的天花板量化出来，
用数据回答"网络还有没有空间、空间在哪"：

  A. 逐图 λ-oracle     ：每张图在 {不动, λ=0.3~1.2} 里选 PSNR 最优
                         → 判断"自适应调参"的空间（图级参数）
  B. 增益图 oracle      ：O' = μ + (O−μ)·g 的两种分辨率解析最优解
       B1 8×8 网格      ：块内最小二乘出增益，再双线性放大（对应网络能输出的分辨率）
       B2 逐像素        ：逐像素最小二乘出增益（数学上界）
                         → 判断"网络估增益图"（v3 哲学：网络出参数、公式重建）的空间
  C. 经典暗通道去雾     ：He 2009（暗通道先验 + 导向滤波）作用于 v3 输出 / 原图
                         → 纯传统对照：验证"把去反射当去雾"是否成立

oracle 用了 val 真值，只用于判断上界，不是可用结果。
结论写入 结果/审计/defog_horizon.txt，并出对比图 defog_horizon.png
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)
from probe_contrast_restore import contrast_restore, local_stats

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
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


# ---------------- B：增益图 oracle ----------------

def grid_gain_oracle(O, GT, k=21, grid=8, g_lo=0.5, g_hi=2.5):
    """8×8 网格增益：每块用最小二乘解最优 g（ΣDG / ΣDD），双线性放大回全图"""
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, sd = local_stats(og, k)
    D = O.astype(np.float32) - mu[:, :, None]
    G = GT.astype(np.float32) - mu[:, :, None]
    h, w = og.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    gmap = np.ones((grid, grid), np.float32)
    for i in range(grid):
        for j in range(grid):
            Dp = D[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            Gp = G[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            num = float((Dp * Gp).sum())
            den = float((Dp * Dp).sum())
            gmap[i, j] = num / max(den, 1e-6)
    gmap = np.clip(gmap, g_lo, g_hi)
    gfull = cv2.resize(gmap, (w, h), interpolation=cv2.INTER_LINEAR)
    out = mu[:, :, None] + D * gfull[:, :, None]
    return np.clip(out, 0, 255)


def pixel_gain_oracle(O, GT, k=21, g_lo=0.5, g_hi=2.5, smooth=3.0):
    """逐像素增益：g = Σ_c D_c·G_c / Σ_c D_c²，分母加保护，再高斯平滑一下"""
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, sd = local_stats(og, k)
    D = O.astype(np.float32) - mu[:, :, None]
    G = GT.astype(np.float32) - mu[:, :, None]
    num = (D * G).sum(axis=2)
    den = (D * D).sum(axis=2)
    g = num / np.maximum(den, 3 * 25.0)
    g = np.clip(g, g_lo, g_hi)
    if smooth and smooth > 0:
        g = cv2.GaussianBlur(g, (0, 0), smooth)
        g = np.clip(g, g_lo, g_hi)
    out = mu[:, :, None] + D * g[:, :, None]
    return np.clip(out, 0, 255)


# ---------------- C：经典暗通道去雾（He 2009） ----------------

def dark_channel_defog(X, omega=0.95, patch=15, t0=0.1, gf_r=60, gf_eps=1e-3):
    """标准暗通道去雾，输入 float 图（BGR），返回去雾结果

    gf_eps 按 He 论文的 [0,1] 归一化单位给（默认 1e-3），内部乘 255² 换算到
    8U 引导图的原始灰阶单位。历史版本直接把它传给 OpenCV（8U 引导按 0~255
    算方差），相当于 eps≈0，近均匀区病态放大约 65025 倍。
    """
    u = np.clip(X, 0, 255).astype(np.uint8)
    # 暗通道 = min(RGB) 再做最小值滤波
    mn = np.min(u.astype(np.float32), axis=2)
    dark = cv2.erode(mn, np.ones((patch, patch), np.uint8))
    # 大气光 A：暗通道最亮的 0.1% 像素处原图均值
    n = dark.size
    idx = np.argsort(dark.ravel())[-max(int(n * 0.001), 1):]
    A = u.reshape(-1, 3)[idx].mean(axis=0).astype(np.float32)
    A = np.maximum(A, 1.0)
    # 透射率 t = 1 - omega * dark / mean(A)，导向滤波精化
    darkn = np.clip(dark / A.mean(), 0, 1)
    t = 1.0 - omega * darkn
    g = cv2.cvtColor(u, cv2.COLOR_BGR2GRAY)
    t = cv2.ximgproc.guidedFilter(guide=g, src=t, radius=gf_r,
                                  eps=gf_eps * 255.0 * 255.0)
    t = np.clip(t, t0, 1.0)
    # 场景辐射复原 T = (X - A) / t + A
    out = (X.astype(np.float32) - A[None, None, :]) / t[:, :, None] + A[None, None, :]
    return np.clip(out, 0, 255)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "defog_horizon.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("探针 89：去雾视野天花板（逐图λ / 增益图oracle / 暗通道去雾）")
    P("注意：oracle 用了 val 真值，只判断上界，不是可用结果")
    P("=" * 82)

    LAMS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.2]   # 0 = 不做（v3 原样）

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rows = {k: [] for k in ["base", "v3", "fix", "lam_oracle", "grid8",
                            "pix", "pix_ns", "dc_O", "dc_O_soft", "dc_I"]}
    cached = []   # 缓存前 2 张强档图用于出对比图

    with torch.no_grad():
        for i, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            R = infer(net, I)
            If = I.astype(np.float32)
            O = np.clip(If - R[:, :, None], 0, 255)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)

            rows["base"].append(psnr(Ic, Tc))
            rows["v3"].append(psnr(O[CROP:-CROP, CROP:-CROP], Tc))

            # 固定 λ=0.5（当前定稿档）
            Ofix = contrast_restore(O, R, 0.5, 21)
            rows["fix"].append(psnr(Ofix[CROP:-CROP, CROP:-CROP], Tc))

            # 逐图 λ-oracle
            best = rows["v3"][-1]
            for l in LAMS:
                if l <= 0:
                    continue
                O2 = contrast_restore(O, R, l, 21)
                p = psnr(O2[CROP:-CROP, CROP:-CROP], Tc)
                if p > best:
                    best = p
            rows["lam_oracle"].append(best)

            # 增益图 oracle
            Og = grid_gain_oracle(O, T.astype(np.float32))
            rows["grid8"].append(psnr(Og[CROP:-CROP, CROP:-CROP], Tc))
            Op = pixel_gain_oracle(O, T.astype(np.float32), smooth=3.0)
            rows["pix"].append(psnr(Op[CROP:-CROP, CROP:-CROP], Tc))
            Opn = pixel_gain_oracle(O, T.astype(np.float32), smooth=0)
            rows["pix_ns"].append(psnr(Opn[CROP:-CROP, CROP:-CROP], Tc))

            # 暗通道去雾三档
            d1 = dark_channel_defog(O, omega=0.95, t0=0.1)
            rows["dc_O"].append(psnr(d1[CROP:-CROP, CROP:-CROP], Tc))
            d2 = dark_channel_defog(O, omega=0.6, t0=0.5)
            rows["dc_O_soft"].append(psnr(d2[CROP:-CROP, CROP:-CROP], Tc))
            d3 = dark_channel_defog(If, omega=0.95, t0=0.1)
            rows["dc_I"].append(psnr(d3[CROP:-CROP, CROP:-CROP], Tc))

            # 缓存强档图（PSNR 输入 < 24）出对比图用
            if len(cached) < 2 and rows["base"][-1] < 24:
                cached.append((f, I, T, O, Ofix, Og, Op, d1))

            if (i + 1) % 50 == 0:
                P(f"  验证 {i + 1}/{len(vf)} …")

    base = np.array(rows["base"])
    v3a = np.array(rows["v3"])
    strong = base < 24

    P(f"\n{'=' * 80}")
    P(f"val_300 结果（n = {len(base)}）")
    P("=" * 80)
    P(f"{'方案':34s} {'PSNR':>9s} {'增益':>9s} {'强档':>9s} {'变差':>6s}")
    P("-" * 80)
    names = [
        ("输入基线", "base", None),
        ("v3 原样", "v3", None),
        ("v3+固定λ=0.5（当前定稿）", "fix", None),
        ("A 逐图λ-oracle（上界）", "lam_oracle", None),
        ("B1 8×8网格增益oracle（上界）", "grid8", None),
        ("B2 逐像素增益oracle 平滑（上界）", "pix", None),
        ("B2 逐像素增益oracle 不平滑（上界）", "pix_ns", None),
        ("C1 暗通道去雾作用于O（标准）", "dc_O", None),
        ("C2 暗通道去雾作用于O（轻度）", "dc_O_soft", None),
        ("C3 暗通道去雾作用于原图I", "dc_I", None),
    ]
    for nm, key, _ in names:
        a = np.array(rows[key])
        if key == "base":
            P(f"{nm:34s} {a.mean():9.3f} {'—':>9s} {'—':>9s} {'—':>6s}")
        else:
            d = a - base
            P(f"{nm:34s} {a.mean():9.3f} {d.mean():+9.3f} {d[strong].mean():+9.3f} "
              f"{int((d < -0.1).sum()):6d}")

    P("\n解读要点：")
    P("  1) A 与 定稿 的差距 = 图级自适应参数的空间；")
    P("  2) B1 与 v3 的差距 = 『网络输出 8×8 增益图』这条路的可学空间（最现实）；")
    P("  3) B2 是数学上界：连逐像素增益都到不了多高，说明增益图参数化本身到顶；")
    P("  4) C 若大幅为负 → 暗通道去雾不适配（雾假设不成立或作用对象错了）。")

    # ---------------- 出对比图 ----------------
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)

    for gi, (f, I, T, O, Ofix, Og, Op, d1) in enumerate(cached):
        h, w = I.shape[:2]
        s = 512
        y0, x0 = (h - s) // 2, (w - s) // 2
        crops = [I, T, O, Ofix, Og, Op, d1]
        labels = ["输入", "真值", "v3", "v3+固定λ0.5", "B1 8×8增益oracle", "B2 逐像素oracle", "C1 暗通道去雾"]
        # 2 行 4 列
        canvas = Image.new("RGB", (s * 4 + 30, s * 2 + 90), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(zip(crops, labels)):
            r, c = divmod(j, 4)
            patch = Image.fromarray(np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8))
            canvas.paste(patch, (c * (s + 10), r * (s + 20) + 40))
            dr.text((c * (s + 10) + 8, r * (s + 20) + 10), lb, fill="black", font=font)
        # 标题行写 PSNR（局部裁剪区）
        y0c, x0c = y0 + CROP, x0 + CROP
        Tp = T[y0c:y0c + s - 2 * CROP, x0c:x0c + s - 2 * CROP].astype(np.float64)
        pss = [psnr(x[y0c:y0c + s - 2 * CROP, x0c:x0c + s - 2 * CROP].astype(np.float64), Tp) for x in crops]
        dr.text((10, 8), f"{f}  局部512  " + "  ".join(
            f"{lb}:{p:.1f}" for lb, p in zip(labels, pss)), fill="black", font=font)
        path = os.path.join(OUT, f"defog_horizon_{gi}.png")
        canvas.save(path)
        P(f"对比图：{path}")

    log.close()


if __name__ == "__main__":
    main()
