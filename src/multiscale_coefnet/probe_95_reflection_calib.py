# -*- coding: utf-8 -*-
"""
探针 95：纯传统校准——直接修正反射层 R̂ 的"幅度 + 颜色"

背景（探针 94）：
  v3 在反射区只减掉约 36% 的残差；强反射图需要 1.2~1.5 倍幅度；
  而且反射是彩色的（val_0024 需要 B 1.44× / G 0.82× / R 0.56×），
  灰阶 R̂ 均匀减 → 残余偏色，视觉上"反射没去掉"。

本探针不改网络，只给 R̂ 加两级"传统校准"：
  第 1 级：整图逐通道缩放 k_c（3 个数），修正反射的颜色
  第 2 级：8×8 块级幅度缩放 k_b，修正"反射强的地方欠减得多"
  两级系数都由**训练集上的统计特征线性回归**预测，推理时不需要真值。

对照与上界：
  v3 原样 / 逐图 oracle k_c / 块级 oracle / 两级 oracle / 两级预测
结果写入 结果/审计/reflection_calib.txt，并出 val_0024 对比图。
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, multiscale_basis, build_reflection

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"

G = 8                # 块网格 8×8
CROP = 4
NTRAIN = 300
KC_CLIP = (0.6, 2.0)
KB_CLIP = (0.5, 2.5)
LAM = 1e-2           # 岭回归正则


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def infer_R(net, I32):
    """当前 v3 的反射层估计（真实输出，不截断）"""
    g8 = np.clip(I32, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(g8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    basis = multiscale_basis(gray)
    X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
    Bs = torch.from_numpy(basis[None]).float().to(DEV)
    with torch.no_grad():
        R = build_reflection(net(X), Bs, (I32.shape[0], I32.shape[1]))[0, 0].cpu().numpy()
    return R


def blk(x, g=G):
    """缩到 g×g 的块均值（INTER_AREA 即块内平均）"""
    return cv2.resize(x.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA)


def img_feats(I32, R):
    """整图特征（预测逐通道 k_c 用）"""
    aR = np.abs(R)
    return np.array([
        R.mean(), aR.mean(), float(np.percentile(aR, 95)),
        I32[..., 0].mean(), I32[..., 1].mean(), I32[..., 2].mean(),
        float(I32.std()), float((I32.max(2) > 250).mean()),
    ], np.float64)


def block_feats(I32, R):
    """8×8 块特征（预测块级幅度 k_b 用）——只依赖 I 和 R，推理可用"""
    og = cv2.cvtColor(np.clip(I32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    O = I32 - R[:, :, None]
    mu = cv2.blur(og, (21, 21))
    sd = np.sqrt(np.maximum(cv2.blur(og * og, (21, 21)) - mu * mu, 0))
    aR = np.abs(R)
    im_aR = float(aR.mean()) + 1e-6
    F = np.stack([
        blk(aR),
        blk(R),
        blk(R * R),
        blk(og),
        blk(sd),
        np.full((G, G), im_aR, np.float32),
        blk(aR) / im_aR,
        blk((aR > 10).astype(np.float32)),
    ], axis=0)                                   # (8,G,G)
    return F


def ridge_fit(A, Y, lam=LAM):
    """带截距列的岭回归；Y 可为 (n,) 或 (n,m)"""
    P = A.T @ A + lam * np.eye(A.shape[1])
    Q = A.T @ Y
    return np.linalg.solve(P, Q)


def ridge_fit_w(A, Y, w, lam=LAM):
    """加权岭回归（w 为每行权重）"""
    sw = np.sqrt(w)[:, None]
    return ridge_fit(A * sw, Y * sw if Y.ndim > 1 else Y * sw.ravel(), lam)


def std_fit(X):
    Xm = X.mean(0)
    Xs = X.std(0) + 1e-9
    return Xm, Xs


def standardize(X, Xm, Xs):
    return (X - Xm) / Xs


def main():
    log = open(os.path.join(OUT, "reflection_calib.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    P("=" * 80)
    P("探针 95：纯传统校准反射层 R̂（逐通道色偏 + 块级幅度）")
    P("=" * 80)

    # ---------------- 训练集：收集统计量（一遍推理） ----------------
    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(0)
    sel = rng.choice(len(tf), NTRAIN, replace=False)

    IF, KC = [], []                                  # 整图特征 / k_c 标签
    BF, BS, BRR = [], [], []                         # 块特征 / 块内 ΣR·D_c / 块内 ΣR²
    used = 0
    for k, idx in enumerate(sel):
        f = tf[idx]
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I32 = I.astype(np.float32)
        D = I32 - T.astype(np.float32)
        R = infer_R(net, I32)
        used += 1
        IF.append(img_feats(I32, R))
        den = float((R * R).sum()) + 1e-9
        KC.append(np.clip((R[:, :, None] * D).sum((0, 1)) / den, *KC_CLIP))
        F = block_feats(I32, R)                      # (8,G,G)
        # 块内统计（用整图缩放的均值 × 块面积即可，比例不变）
        S_c = [blk(R * D[..., c]) * (R.shape[0] * R.shape[1] / (G * G)) for c in range(3)]
        S_rr = blk(R * R) * (R.shape[0] * R.shape[1] / (G * G))
        BF.append(F.reshape(8, -1).T)
        BS.append(np.stack(S_c, 0).reshape(3, -1).T)
        BRR.append(S_rr.reshape(-1))
        if (k + 1) % 50 == 0:
            P(f"  训练统计 {k + 1}/{NTRAIN} …")
    P(f"训练集有效 {used} 张")

    IF = np.array(IF)
    KC = np.array(KC)
    BF = np.concatenate(BF)          # (n_blk, 8)
    BS = np.concatenate(BS)          # (n_blk, 3)
    BRR = np.concatenate(BRR)        # (n_blk,)

    # ---- 第 1 级：整图逐通道 k_c ----
    Xm, Xs = std_fit(IF)
    A = np.hstack([standardize(IF, Xm, Xs), np.ones((len(IF), 1))])
    coef_kc = ridge_fit(A, KC)
    pred_kc = A @ coef_kc
    P(f"\n【第1级】整图逐通道 k_c 回归")
    P(f"  训练集 k_c 均值 {np.round(KC.mean(0), 3)}  std {np.round(KC.std(0), 3)}")
    P(f"  拟合相关 {[round(float(np.corrcoef(pred_kc[:, c], KC[:, c])[0, 1]), 3) for c in range(3)]}")
    P(f"  预测越界比例 {float(((pred_kc < KC_CLIP[0]) | (pred_kc > KC_CLIP[1])).mean()):.2%}")

    # ---- 第 2 级：块级幅度 k_b（标签用训练集自己的 k_c 预测值构造） ----
    kc_tr = np.clip(pred_kc, *KC_CLIP)
    # 还原成每个块对应的图索引，才能取该图的 k_c
    nb_per = (G * G)
    kc_blk = np.repeat(kc_tr, nb_per, axis=0)
    num = (kc_blk * BS).sum(1)
    den = (kc_blk ** 2).sum(1) * BRR + 1e-9
    kb_lab = np.clip(num / den, *KB_CLIP)
    w = BRR / (np.median(BRR) + 1e-9)                 # 权重 = 块的 R 能量
    w = np.clip(w, 0.05, 20.0)
    Bm, Bs_ = std_fit(BF)
    Ab = np.hstack([standardize(BF, Bm, Bs_), np.ones((len(BF), 1))])
    coef_kb = ridge_fit_w(Ab, kb_lab, w)
    pred_kb = np.clip(Ab @ coef_kb, *KB_CLIP)
    P(f"\n【第2级】块级幅度 k_b 回归（n={len(BF)} 块）")
    P(f"  训练集块级 k_b 均值 {kb_lab.mean():.3f} std {kb_lab.std():.3f}")
    P(f"  拟合相关 {float(np.corrcoef(pred_kb, kb_lab)[0, 1]):.3f}")

    np.savez(os.path.join(WDIR, "refl_calib.npz"),
             Xm=Xm, Xs=Xs, coef_kc=coef_kc,
             Bm=Bm, Bs=Bs_, coef_kb=coef_kb,
             G=G, KC_CLIP=np.array(KC_CLIP), KB_CLIP=np.array(KB_CLIP))
    P(f"系数已存 → {os.path.join(WDIR, 'refl_calib.npz')}")

    # ---------------- val 评测 ----------------
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    res = {k: [] for k in ["base", "v3", "kc", "kb", "both",
                           "kc_o", "both_o", "kstar_o"]}
    keep = {}
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        D = I32 - T32
        R = infer_R(net, I32)
        h, w = R.shape
        Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)

        # 预测
        xf = (img_feats(I32, R) - Xm) / Xs
        kc_p = np.clip(np.r_[xf, 1.0] @ coef_kc, *KC_CLIP)
        F = block_feats(I32, R)
        bf = (F.reshape(8, -1).T - Bm) / Bs_
        Ab = np.hstack([bf, np.ones((len(bf), 1))])
        kb_p = np.clip(Ab @ coef_kb, *KB_CLIP).reshape(G, G)
        kb_full = cv2.resize(kb_p.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        # oracle
        den = float((R * R).sum()) + 1e-9
        kc_o = np.clip((R[:, :, None] * D).sum((0, 1)) / den, *KC_CLIP)
        S_c = [blk(R * D[..., c]) for c in range(3)]
        S_rr = blk(R * R)
        num_o = (kc_o[None, None, :] * np.stack(S_c, -1)).sum(-1)
        den_o = (kc_o ** 2).sum() * S_rr + 1e-9
        kb_o = np.clip(num_o / den_o, *KB_CLIP)
        kb_o_full = cv2.resize(kb_o.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        ks_o = float(np.clip((R[:, :, None] * D).sum() / (3 * (R * R).sum() + 1e-9), 0.5, 2.5))

        def ev_RO(Rref):
            O = np.clip(I32 - Rref, 0, 255)
            return psnr(O[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc)

        res["base"].append(psnr(I32[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        res["v3"].append(ev_RO(R[:, :, None]))
        res["kc"].append(ev_RO(R[:, :, None] * kc_p[None, None, :]))
        res["kb"].append(ev_RO(R[:, :, None] * kb_full[:, :, None]))
        res["both"].append(ev_RO(R[:, :, None] * kc_p[None, None, :] * kb_full[:, :, None]))
        res["kc_o"].append(ev_RO(R[:, :, None] * kc_o[None, None, :]))
        res["both_o"].append(ev_RO(R[:, :, None] * kc_o[None, None, :] * kb_o_full[:, :, None]))
        res["kstar_o"].append(ev_RO(R[:, :, None] * ks_o))

        if f == "val_0024.jpg":
            keep[f] = (I32, T32, R, kb_full, kc_p, kb_p, kc_o, kb_o_full)
        if (k + 1) % 60 == 0:
            P(f"  val {k + 1}/{len(vf)} …")

    base = np.array(res["base"])
    v3 = np.array(res["v3"])
    P(f"\n{'=' * 70}")
    P("val_300 结果（官方口径：四周裁 4、全通道）")
    P("=" * 70)
    P(f"  输入基线             : {base.mean():7.3f}")
    P(f"  v3 原样              : {v3.mean():7.3f}  ({v3.mean() - base.mean():+.3f})")
    for tag, name in [("kc", "逐通道 k_c（预测）"), ("kb", "块级 k_b（预测）"),
                      ("both", "两级校准（预测）"),
                      ("kstar_o", "oracle 逐图 k*"), ("kc_o", "oracle 逐通道 k_c"),
                      ("both_o", "oracle 两级")]:
        a = np.array(res[tag])
        P(f"  {name:20s}: {a.mean():7.3f}  ({a.mean() - base.mean():+.3f} 总 / "
          f"{a.mean() - v3.mean():+.3f} 相对 v3)")

    # ---------------- 对比图 ----------------
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
    for f, (I32, T32, R, kb_full, kc_p, kb_p, kc_o, kb_o_full) in keep.items():
        s = 512
        Dm = np.abs(I32 - T32).mean(2)
        hh, ww = Dm.shape
        best, pos = -1, (0, 0)
        for y in range(0, hh - s + 1, 64):
            for x in range(0, ww - s + 1, 64):
                v = float(Dm[y:y + s, x:x + s].mean())
                if v > best:
                    best, pos = v, (y, x)
        y0, x0 = pos
        O_both = np.clip(I32 - R[:, :, None] * kc_p[None, None, :] * kb_full[:, :, None], 0, 255)
        O_orc = np.clip(I32 - R[:, :, None] * kc_o[None, None, :] * kb_o_full[:, :, None], 0, 255)
        panels = [
            (I32, "输入"),
            (T32, "真值"),
            (np.clip(I32 - R[:, :, None], 0, 255), "v3  I−R̂"),
            (O_both, f"两级校准 k_c={np.round(kc_p, 2)}"),
            (O_orc, "oracle 两级（上界）"),
            (np.stack([np.clip(np.abs(kb_full) / 2.0 * 255, 0, 255)] * 3, 2), "块级 k_b 热图"),
        ]
        Tp = T32[y0:y0 + s, x0:x0 + s].astype(np.float64)
        canvas = Image.new("RGB", (s * 3 + 20, (s + 34) * 2 + 10), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(panels):
            py = (j // 3) * (s + 34)
            px = (j % 3) * (s + 10)
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(patch), (px, py + 28))
            dr.text((px + 6, py + 4), f"{lb}   {p:.1f} dB", fill="black", font=font)
        path = os.path.join(OUT, "reflection_calib_" + f.replace(".jpg", "") + ".png")
        canvas.save(path)
        P(f"对比图：{path}")

    log.close()


if __name__ == "__main__":
    main()
