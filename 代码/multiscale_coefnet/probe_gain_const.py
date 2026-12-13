# -*- coding: utf-8 -*-
"""
探针 91：全局常数增益的系统扫描（探针 90 的跟进）

探针 90 发现：v3 + 恒定 g=1.05（局部对比度拉伸）= 31.615，超过门控定稿 31.564，
且逐图 oracle 上界只差 0.16、可预测性贡献仅 +0.008 → 本质是"全局校准"而非"逐图自适应"。

本探针（所有常数在训练集拟合，val 只做验证——诚实做法）：
  1. 灰度常数增益：全局 LS 拟合 g（train），val 应用；μ 用 box k=21
  2. 逐通道常数增益：每通道单独 LS（train），val 应用
  3. 高斯 μ 变体：μ = GaussianBlur(σ)，σ ∈ {5, 9, 15}，g 各自 train 拟合
     （= 经典 unsharp masking，纯传统！）
  4. 组合：常数增益 + 门控 λ=0.5 对比度恢复（反射强图再局部恢复）
  5. 参考曲线：val 上扫 g（oracle 参考，不作为结果）

出对比图 gain_const_compare.png。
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


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def mu_of(O, mode="box", k=K, sig=9):
    og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if mode == "box":
        mu, _ = local_stats(og, k)
    else:
        mu = cv2.GaussianBlur(og, (0, 0), sig)
    return mu


def apply_const(O, g, mode="box", k=K, sig=9):
    """g 可为标量或 3 元组；O' = μ + (O−μ)·g"""
    mu = mu_of(O, mode, k, sig)
    D = O.astype(np.float32) - mu[:, :, None]
    if np.isscalar(g):
        out = mu[:, :, None] + D * g
    else:
        out = mu[:, :, None] + D * np.array(g, np.float32)[None, None, :]
    return np.clip(out, 0, 255)


def ls_gain(O, T, mode="box", k=K, sig=9, per_ch=False):
    """在单张图上解 LS 增益（返回标量或 3 元组）"""
    mu = mu_of(O, mode, k, sig)
    D = O.astype(np.float32) - mu[:, :, None]
    G = T.astype(np.float32) - mu[:, :, None]
    if per_ch:
        return [float((D[..., c] * G[..., c]).sum() / max((D[..., c] ** 2).sum(), 1e-6)) for c in range(3)]
    num = float((D * G).sum())
    den = float((D * D).sum())
    return num / max(den, 1e-6)


def gate_on(R):
    """图级门控（与定稿一致）：R̂ p95 > 25"""
    Rf = R.astype(np.float32)
    return float(np.percentile(Rf, 95)) > 25.0


def main():
    log = open(os.path.join(OUT, "gain_const.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 76)
    P("探针 91：全局常数增益系统扫描（train 拟合 / val 验证）")
    P("=" * 76)

    # ---- 1. 训练集拟合 ----
    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(0)
    sel = rng.choice(len(tf), 300, replace=False)
    acc = {"box": [0.0, 0.0], "g5": [0.0, 0.0], "g9": [0.0, 0.0], "g15": [0.0, 0.0]}
    acc_ch = [[0.0, 0.0] for _ in range(3)]
    ntr = 0
    for k, idx in enumerate(sel):
        f = tf[idx]
        O = imread_cn(os.path.join(CACHE, "train_out", f))
        T = imread_cn(os.path.join(TGT, f))
        if O is None or T is None or O.shape != T.shape:
            continue
        ntr += 1
        for key, mode, sig in [("box", "box", 0), ("g5", "gauss", 5), ("g9", "gauss", 9), ("g15", "gauss", 15)]:
            # 逐图分子分母累加（等价于全 train 的全局 LS）
            mu = mu_of(O, mode, K, sig)
            D = O.astype(np.float32) - mu[:, :, None]
            G = T.astype(np.float32) - mu[:, :, None]
            acc[key][0] += float((D * G).sum())
            acc[key][1] += float((D * D).sum())
        mu = mu_of(O, "box", K, 0)
        D = O.astype(np.float32) - mu[:, :, None]
        G = T.astype(np.float32) - mu[:, :, None]
        for c in range(3):
            acc_ch[c][0] += float((D[..., c] * G[..., c]).sum())
            acc_ch[c][1] += float((D[..., c] ** 2).sum())
        if (k + 1) % 100 == 0:
            P(f"  train 拟合 {k + 1}/300 …")

    g_fit = {key: acc[key][0] / max(acc[key][1], 1e-6) for key in acc}
    g_ch = [acc_ch[c][0] / max(acc_ch[c][1], 1e-6) for c in range(3)]
    P(f"\n训练集全局 LS 拟合（n={ntr}）：")
    for key, lbl in [("box", "box μ(k=21)"), ("g5", "高斯 μ σ=5"), ("g9", "高斯 μ σ=9"), ("g15", "高斯 μ σ=15")]:
        P(f"  {lbl:14s}: g = {g_fit[key]:.4f}")
    P(f"  逐通道(box):  g = [{g_ch[0]:.4f}, {g_ch[1]:.4f}, {g_ch[2]:.4f}]")

    # ---- 2. val 验证 ----
    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))
    rows = {k: [] for k in ["base", "v3", "box", "g5", "g9", "g15", "ch", "box_gate", "ch_gate"]}
    sweep = {}   # val 参考曲线（oracle）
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
        gate = gate_on(Rf)

        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
        rows["base"].append(psnr(Ic, Tc))
        rows["v3"].append(psnr(Of[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        rows["box"].append(psnr(apply_const(Of, g_fit["box"])[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        for key, sig in [("g5", 5), ("g9", 9), ("g15", 15)]:
            rows[key].append(psnr(apply_const(Of, g_fit[key], "gauss", K, sig)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        rows["ch"].append(psnr(apply_const(Of, g_ch)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        # 组合：常数增益 + 门控 λ 恢复
        for nm, gbase in [("box_gate", g_fit["box"]), ("ch_gate", None)]:
            if gate:
                Og = apply_const(Of, gbase) if gbase is not None else apply_const(Of, g_ch)
                # 门控图再做 λ=0.5 恢复（基于 R̂）
                Og = contrast_restore(Og, Rf, 0.5, 21)
            else:
                Og = apply_const(Of, gbase) if gbase is not None else apply_const(Of, g_ch)
            rows[nm].append(psnr(Og[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))

        # 参考曲线（val 扫 g，不作为结果）
        for g in (1.02, 1.03, 1.04, 1.05, 1.06, 1.08, 1.10):
            p = psnr(apply_const(Of, g)[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc)
            sweep.setdefault(g, []).append(p)

        if len(cached) < 2 and rows["base"][-1] < 24:
            cached.append((f, I, T, Of, Rf))
        if (k + 1) % 100 == 0:
            P(f"  val {k + 1}/{len(vf)} …")

    base = np.array(rows["base"])
    strong = base < 24
    P(f"\n{'=' * 70}")
    P(f"val_300 结果（n={len(base)}，全部常数来自训练集拟合）")
    P("=" * 70)
    disp = [
        ("输入基线", "base"), ("v3 原样", "v3"),
        (f"v3+box常数g={g_fit['box']:.3f}", "box"),
        (f"v3+高斯σ=5 g={g_fit['g5']:.3f}", "g5"),
        (f"v3+高斯σ=9 g={g_fit['g9']:.3f}", "g9"),
        (f"v3+高斯σ=15 g={g_fit['g15']:.3f}", "g15"),
        (f"v3+逐通道 g={[round(x,3) for x in g_ch]}", "ch"),
        (f"v3+box常数+门控λ恢复", "box_gate"),
        (f"v3+逐通道+门控λ恢复", "ch_gate"),
    ]
    for nm, key in disp:
        a = np.array(rows[key])
        if key == "base":
            P(f"  {nm:36s}: {a.mean():9.3f}")
        else:
            d = a - base
            P(f"  {nm:36s}: {a.mean():9.3f} ({d.mean():+.3f})  强档 {d[strong].mean():+.3f}  "
              f"变差 {int((d < -0.1).sum())}")
    P("\n参考：val 扫 g 曲线（oracle 参考，不作为结果）")
    for g in sorted(sweep):
        P(f"  g={g:.2f}: {np.mean(sweep[g]):.3f}")

    # ---- 3. 对比图 ----
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
    for gi, (f, I, T, Of, Rf) in enumerate(cached):
        s = 512
        h, w = Of.shape[:2]
        rs = cv2.resize(Rf, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        gy, gx = np.unravel_index(np.argmax(rs), rs.shape)
        y0 = int(np.clip(gy * 8 - s // 2, 0, h - s))
        x0 = int(np.clip(gx * 8 - s // 2, 0, w - s))
        Og1 = apply_const(Of, g_fit["box"])
        Og2 = contrast_restore(apply_const(Of, g_fit["box"]), Rf, 0.5, 21)
        imgs = [I, T, Of, Og1, Og2]
        labels = ["输入", "真值", "v3", f"v3+常数g={g_fit['box']:.2f}", "v3+常数+门控λ"]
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
        path = os.path.join(OUT, f"gain_const_compare_{gi}.png")
        canvas.save(path)
        P(f"对比图：{path}")
    log.close()


if __name__ == "__main__":
    main()
