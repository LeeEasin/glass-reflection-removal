# -*- coding: utf-8 -*-
"""
探针 92b：块级增益回归的加强版（丰富特征 + 与门控λ组合）

探针 92：4 特征线性回归已到 31.658（+2.594），oracle 32.059。
信号主要来自 R̂（相关 +0.511：反射强 → v3 欠恢复 → 需要更大增益）。
本探针：
  1. 特征 4 → 8 个（R̂ p95、R̂²、t̂ p10、log D 能量等）
  2. 验证组合：块级回归增益 + 门控λ恢复
  3. 出对比图
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_contrast_restore import local_stats, contrast_restore

CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
K = 21
G = 8
G_LO, G_HI = 1.0, 2.5


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def block_all(O, T, Rf):
    """一次算出：g* oracle、8 特征图、mu（供重建）"""
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu, sd = local_stats(og, K)
    h, w = og.shape
    ys = np.linspace(0, h, G + 1).astype(int)
    xs = np.linspace(0, w, G + 1).astype(int)
    D = O.astype(np.float32) - mu[:, :, None]
    Gm = T.astype(np.float32) - mu[:, :, None]
    q70 = float(np.percentile(sd, 70))
    t = np.clip(sd / max(q70, 1.0), 0.45, 1.0)
    gmap = np.ones((G, G), np.float32)
    F = np.zeros((8, G, G), np.float32)
    for i in range(G):
        for j in range(G):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            Dp = D[sl]
            Gp = Gm[sl]
            npx = Dp.shape[0] * Dp.shape[1]
            gmap[i, j] = np.clip(float((Dp * Gp).sum()) / max(float((Dp * Dp).sum()), 1e-6), G_LO, G_HI)
            rm = float(Rf[sl].mean())
            F[0, i, j] = rm
            F[1, i, j] = float(np.percentile(Rf[sl], 95))
            F[2, i, j] = rm * rm
            F[3, i, j] = float(t[sl].mean())
            F[4, i, j] = float(np.percentile(t[sl], 10))
            F[5, i, j] = float(sd[sl].mean())
            F[6, i, j] = float(og[sl].mean())
            F[7, i, j] = float(np.log((Dp * Dp).sum() / npx + 1.0))
    return gmap, F, mu


def apply_block_gain(O, gmap, mu):
    h, w = O.shape[:2]
    gfull = cv2.resize(gmap, (w, h), interpolation=cv2.INTER_LINEAR)
    D = O.astype(np.float32) - mu[:, :, None]
    out = mu[:, :, None] + D * gfull[:, :, None]
    return np.clip(out, 0, 255)


def main():
    log = open(os.path.join(OUT, "block_gain2.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 74)
    P("探针 92b：块级增益回归加强版（8 特征 + 门控λ组合）")
    P("=" * 74)

    # ---- train 拟合 ----
    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(0)
    sel = rng.choice(len(tf), 300, replace=False)
    FX, FY = [], []
    for k, idx in enumerate(sel):
        f = tf[idx]
        O = imread_cn(os.path.join(CACHE, "train_out", f))
        T = imread_cn(os.path.join(TGT, f))
        R = cv2.imdecode(np.fromfile(os.path.join(CACHE, "train_R", f), dtype=np.uint8), -1)
        if O is None or T is None or R is None or O.shape != T.shape:
            continue
        gmap, F, _ = block_all(O, T, R.astype(np.float32) / 5.0)
        FX.append(F.reshape(8, -1).T)
        FY.append(gmap.flatten())
        if (k + 1) % 150 == 0:
            P(f"  train {k + 1}/300 …")
    X = np.concatenate(FX)
    Y = np.concatenate(FY)
    fnames = ["R̂均值", "R̂p95", "R̂均值²", "t̂均值", "t̂p10", "σ均值", "亮度", "log D能量"]
    for i, fn in enumerate(fnames):
        P(f"  相关 g*×{fn:9s}: {np.corrcoef(X[:, i], Y)[0, 1]:+.3f}")
    Xm = X.mean(0)
    Xs_ = X.std(0) + 1e-9
    Xn = (X - Xm) / Xs_
    A = np.hstack([Xn, np.ones((len(Xn), 1))])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    pred = A @ coef
    P(f"回归：拟合相关 {np.corrcoef(pred, Y)[0, 1]:.3f}  RMSE {float(np.sqrt(((pred - Y) ** 2).mean())):.3f}")
    P(f"系数（标准化）: {np.round(coef[:-1], 3)}  截距 {coef[-1]:.3f}")

    # ---- val 验证 + 组合 ----
    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))
    rows = {k: [] for k in ["base", "v3", "breg8", "breg8_gate", "borc"]}
    cached = []
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(CACHE, "val_input", f))
        O = imread_cn(os.path.join(CACHE, "val_out", f))
        T = imread_cn(os.path.join(VGT, f))
        R = cv2.imdecode(np.fromfile(os.path.join(CACHE, "val_R", f), dtype=np.uint8), -1)
        if I is None or O is None or T is None or R is None or I.shape != T.shape:
            continue
        Of = O.astype(np.float32)
        Rf = R.astype(np.float32) / 5.0

        gmap, F, mu = block_all(Of, T, Rf)
        xn = (F.reshape(8, -1).T - Xm) / Xs_
        gp = np.clip(xn @ coef[:-1] + coef[-1], G_LO, G_HI).reshape(G, G)

        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
        rows["base"].append(psnr(Ic, Tc))
        rows["v3"].append(psnr(Of[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        O1 = apply_block_gain(Of, gp, mu)
        rows["breg8"].append(psnr(O1[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        gate = float(np.percentile(Rf, 95)) > 25.0
        O2 = contrast_restore(O1, Rf, 0.5, 21) if gate else O1
        rows["breg8_gate"].append(psnr(O2[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        rows["borc"].append(psnr(apply_block_gain(Of, gmap, mu)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        if len(cached) < 2 and rows["base"][-1] < 22:
            cached.append((f, I, T, Of, Rf, O1, O2))
        if (k + 1) % 100 == 0:
            P(f"  val {k + 1}/{len(vf)} …")

    base = np.array(rows["base"])
    strong = base < 24
    P(f"\n{'=' * 66}")
    P(f"val_300 结果（n={len(base)}）")
    P("=" * 66)
    for nm, key in [("输入基线", "base"), ("v3 原样", "v3"),
                    ("块级回归增益(8特征)", "breg8"),
                    ("块级回归+门控λ", "breg8_gate"),
                    ("块级 oracle（上界）", "borc")]:
        a = np.array(rows[key])
        if key == "base":
            P(f"  {nm:22s}: {a.mean():9.3f}")
        else:
            d = a - base
            P(f"  {nm:22s}: {a.mean():9.3f} ({d.mean():+.3f})  强档 {d[strong].mean():+.3f}  "
              f"变差 {int((d < -0.1).sum())}")

    # ---- 对比图 ----
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
    for gi, (f, I, T, Of, Rf, O1, O2) in enumerate(cached):
        s = 512
        h, w = Of.shape[:2]
        rs = cv2.resize(Rf, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        gy, gx = np.unravel_index(np.argmax(rs), rs.shape)
        y0 = int(np.clip(gy * 8 - s // 2, 0, h - s))
        x0 = int(np.clip(gx * 8 - s // 2, 0, w - s))
        imgs = [I, T, Of, O1, O2]
        labels = ["输入", "真值", "v3", "v3+块级回归增益", "v3+块级+门控λ"]
        Tp = T[y0:y0 + s, x0:x0 + s].astype(np.float64)
        canvas = Image.new("RGB", (s * 3 + 20, s * 2 + 70), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(zip(imgs, labels)):
            r, c = divmod(j, 3)
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(patch), (c * (s + 10), r * (s + 30) + 40))
            dr.text((c * (s + 10) + 8, r * (s + 30) + 12), f"{lb}  {p:.1f}dB", fill="black", font=font)
        dr.text((10, 8), f"{f}  局部512", fill="black", font=font)
        path = os.path.join(OUT, f"block_gain_compare_{gi}.png")
        canvas.save(path)
        P(f"对比图：{path}")
    log.close()


if __name__ == "__main__":
    main()
