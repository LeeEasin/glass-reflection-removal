# -*- coding: utf-8 -*-
"""
Li & Brown (CVPR 2014) 相对平滑度层分离的 Python 移植与对照

忠实移植 `src/未交付/li_cvpr14_layer/septRelSmo.m`：
  目标：把混合图分成"背景层 L1（保留强边缘）"与"反射层 L2（更平滑）"
  方法：半二次分裂 + 频域闭式解 + 梯度 L0 阈值（3 次迭代）
  调用：lambda=50, lb=0, hb=I, L1 初始=I（与官方 demo.m 一致）

流程：
  1. 训练集 10 张上扫 lambda，选最优
  2. val 30 张（分层抽样）上评测
输出 结果/审计/librown.txt + librown_compare.png
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, TIN, TGT, VIN, VGT

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4


def psf2otf(psf, size):
    """与 MATLAB psf2otf 等价（pad 到 size 后按 size/2 循环移位，再 FFT）

    注意：移位量必须是 **输出尺寸** 的一半（MATLAB 的实现如此），
    不是卷积核的一半——之前写成核的一半是 bug。
    """
    otf = np.zeros(size, np.float64)
    h, w = psf.shape
    otf[:h, :w] = psf
    otf = np.roll(otf, (-(size[0] // 2), -(size[1] // 2)), axis=(0, 1))
    return np.fft.fft2(otf)


def imfilter_circ(x, k):
    """循环边界相关（与 MATLAB imfilter(k,'circular') 等价）"""
    kh, kw = k.shape
    r, c = kh // 2, kw // 2
    out = np.zeros_like(x)
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0:
                out += k[i, j] * np.roll(x, (r - i, c - j), axis=(0, 1))
    return out


def sept_rel_smo(I, lam=50.0, iters=3, thr=0.05):
    """I: [0,1] 的 H×W×3 图像，返回 (背景层 L1, 反射层 L2)"""
    H, W, D = I.shape
    lb = np.zeros((H, W, D))
    hb = I.copy()
    f1 = np.array([[1.0, -1.0]])
    f2 = np.array([[1.0], [-1.0]])
    f3 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float64)
    otfFx = psf2otf(f1, (H, W))
    otfFy = psf2otf(f2, (H, W))
    otfL = psf2otf(f3, (H, W))
    Normin1 = (np.abs(otfL) ** 2)[..., None] * np.fft.fft2(I, axes=(0, 1))
    Denormin1 = (np.abs(otfL) ** 2)[..., None]
    Denormin2 = (np.abs(otfFx) ** 2 + np.abs(otfFy) ** 2)[..., None]
    eps = 1e-16
    L1 = I.copy()
    for it in range(iters):
        beta = 2 ** it / thr
        Denormin = lam * Denormin1 + beta * Denormin2
        gFx = -imfilter_circ(L1, f1)
        gFy = -imfilter_circ(L1, f2)
        t = (np.abs(gFx).sum(2) < 1.0 / beta)[..., None]
        gFx = np.where(t, 0.0, gFx)
        gFy = np.where(t, 0.0, gFy)
        # 构造 Normin2（散度形式，对应上面的梯度）
        Nx = np.concatenate([gFx[:, -1:, :] - gFx[:, :1, :], -np.diff(gFx, 1, axis=1)], axis=1)
        Ny = np.concatenate([gFy[-1:, :, :] - gFy[:1, :, :], -np.diff(gFy, 1, axis=0)], axis=0)
        Normin2 = Nx + Ny
        FL1 = (lam * Normin1 + beta * np.fft.fft2(Normin2, axes=(0, 1))) / (Denormin + eps)
        L1 = np.real(np.fft.ifft2(FL1, axes=(0, 1)))
        # 与 MATLAB 一致的均值平移：拉普拉斯核使直流分量为 0，必须靠平移把均值找回来
        for c in range(D):
            Lt = L1[:, :, c].copy()
            lbc = lb[:, :, c]
            hbc = hb[:, :, c]
            for _ in range(500):
                over = Lt[Lt > hbc].sum()
                under = Lt[Lt < lbc].sum()
                dt = (under + over) * 2.0 / Lt.size
                Lt -= dt
                if abs(dt) < 1.0 / Lt.size:
                    break
            L1[:, :, c] = Lt
        L1 = np.clip(L1, lb, hb)
    return L1, I - L1


def psnr_ab(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def run(I_bgr, lam, alpha=1.0):
    """BGR uint8 → 分离 → 返回背景层（BGR uint8）

    alpha：亮度补偿系数。官方 demo 用 LB*2 显示，说明输出本身偏暗。
    """
    I = np.clip(I_bgr.astype(np.float64) / 255.0, 0, 1)
    L1, _ = sept_rel_smo(I, lam)
    return np.clip(L1 * alpha * 255.0, 0, 255)


def main():
    log = open(os.path.join(OUT, "librown.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 66)
    P("Li & Brown (CVPR 2014) 相对平滑度层分离 —— Python 移植对照")
    P("=" * 66)

    # 1. 训练集选 lambda 与亮度系数 alpha
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))[:10]
    LAMS = [10, 50, 100, 200]
    ALPHAS = [1.0, 1.3, 1.6, 2.0]
    acc = {(l, a): [] for l in LAMS for a in ALPHAS}
    base_t = []
    for f in tf:
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        base_t.append(psnr_ab(I[4:-4, 4:-4].astype(np.float64), T[4:-4, 4:-4].astype(np.float64)))
        Ic = np.clip(I.astype(np.float64) / 255.0, 0, 1)
        for l in LAMS:
            L1, _ = sept_rel_smo(Ic, l)
            for a in ALPHAS:
                O = np.clip(L1 * a * 255.0, 0, 255)
                acc[(l, a)].append(psnr_ab(O[4:-4, 4:-4], T[4:-4, 4:-4].astype(np.float64)))
        P(f"  训练 {len(base_t)}/{len(tf)} …")

    b = float(np.mean(base_t))
    P(f"\n训练集（{len(base_t)} 张，输入 {b:.3f}）：")
    best, best_g = None, -9e9
    for l in LAMS:
        row = []
        for a in ALPHAS:
            g = float(np.mean(acc[(l, a)])) - b
            row.append(f"α={a}:{g:+.2f}")
            if g > best_g:
                best_g, best = g, (l, a)
        P(f"  λ={l:4d}  " + "  ".join(row))
    best_l, best_a = best
    P(f"  → 选 λ={best_l}, α={best_a}（训练集 {best_g:+.3f}）")

    # 2. val 分层 30 张
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    tmp = []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        tmp.append((psnr_ab(I[4:-4, 4:-4].astype(np.float64),
                            T[4:-4, 4:-4].astype(np.float64)), f))
    tmp.sort()
    pick = [f for _, f in tmp[::max(1, len(tmp) // 30)][:30]]

    base_v, out_v = [], []
    keep = {}
    for k, f in enumerate(pick):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        O = run(I, best_l, best_a)
        base_v.append(psnr_ab(I[4:-4, 4:-4].astype(np.float64), T[4:-4, 4:-4].astype(np.float64)))
        out_v.append(psnr_ab(O[4:-4, 4:-4], T[4:-4, 4:-4].astype(np.float64)))
        if f in ("val_0024.jpg", "val_0064.jpg"):
            keep[f] = (I, O.astype(np.uint8), T)
        if (k + 1) % 10 == 0:
            P(f"  val {k + 1}/{len(pick)} …")

    P(f"\nval（{len(pick)} 张）：输入 {np.mean(base_v):.3f} / Li&Brown(λ={best_l},α={best_a}) {np.mean(out_v):.3f}"
      f"  ({np.mean(out_v) - np.mean(base_v):+.3f})")
    P("对照：v3 +2.447 / v5b +3.300 / v5c +3.642")

    # 3. 对比图
    if keep:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)
        rows = []
        for f, (I, O, T) in keep.items():
            s = 480
            h, w = I.shape[:2]
            Dm = np.abs(I.astype(np.float32) - T.astype(np.float32)).mean(2)
            best, pos = -1, (0, 0)
            for y in range(0, h - 512 + 1, 64):
                for x in range(0, w - 512 + 1, 64):
                    v = float(Dm[y:y + 512, x:x + 512].mean())
                    if v > best:
                        best, pos = v, (y, x)
            y0, x0 = pos
            Tp = T[y0:y0 + 512, x0:x0 + 512].astype(np.float64)
            panels = [(I, "输入"), (O, f"Li&Brown λ={best_l} α={best_a}"), (T, "真值")]
            for j, (im, lb) in enumerate(panels):
                patch = np.clip(im[y0:y0 + 512, x0:x0 + 512], 0, 255).astype(np.uint8)
                p = psnr_ab(patch.astype(np.float64), Tp)
                rows.append((f, lb, cv2.resize(patch, (s, s)), p))
        cols = 3
        W_ = cols * (480 + 8)
        H_ = (len(rows) // cols) * (480 + 30) + 30
        canvas = Image.new("RGB", (W_, H_), "white")
        dr = ImageDraw.Draw(canvas)
        for idx, (f, lb, im, p) in enumerate(rows):
            r_, c_ = divmod(idx, cols)
            x = c_ * 488
            y = r_ * 510 + 26
            canvas.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), (x, y))
            dr.text((x + 6, y - 22), f"{f[:9]} {lb} {p:.2f}dB", fill="black", font=font)
        path = os.path.join(OUT, "librown_compare.png")
        canvas.save(path)
        P(f"对比图：{path}")
    log.close()


if __name__ == "__main__":
    main()
