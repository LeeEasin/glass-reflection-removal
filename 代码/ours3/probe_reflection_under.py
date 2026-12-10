# -*- coding: utf-8 -*-
"""
探针 93：R̂ 到底把反射减掉了多少？（回应用户对 val_0024 的质疑）

用户反馈：第二张对比图（val_0024）里大片米黄色反射处理后仍然明显存在。
本探针不看 PSNR 总分，只回答四个问题：

  1. 真值残差 D = I − T 有多大？R̂ 才多大？→ R̂ 低估倍数
  2. 反射的"颜色"是不是灰阶模型去不掉的？→ 逐通道 oracle 缩放 k_c
  3. 同一族 4 个高斯基的"最佳可能"能减掉多少？→ 同族上界（架构上限）
  4. 用训练集诚实地拟合一个全局增益 k，在 val 上到底会不会更好？

输出 结果/审计/reflection_under.txt + 对比图 reflection_under.png
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"

CROP = 4
SIGMAS = (8, 16, 32, 64)
SIGMA = np.array(SIGMAS, np.float32)


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imread_gray_u8(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), -1)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def basis_of(I32):
    """与 v3 完全相同的 4 个高斯基（作用在灰度上）"""
    g = cv2.cvtColor(np.clip(I32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.stack([cv2.GaussianBlur(g, (0, 0), s) for s in SIGMAS], axis=0)   # (4,H,W)


def load(f):
    I = imread_cn(os.path.join(CACHE, "val_input", f))
    O = imread_cn(os.path.join(CACHE, "val_out", f))
    R = imread_gray_u8(os.path.join(CACHE, "val_R", f)).astype(np.float32) / 5.0
    T = imread_cn(os.path.join(VGT, f))
    return I, O, R, T


def main():
    log = open(os.path.join(OUT, "reflection_under.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("探针 93：R̂ 到底减掉了多少反射？（诊断 val_0024 这类强反射图）")
    P("=" * 78)

    vf = sorted(f for f in os.listdir(os.path.join(CACHE, "val_input"))
                if f.lower().endswith((".jpg", ".png")))

    rows = []
    for f in vf:
        I, O, R, T = load(f)
        if I is None or T is None or R is None or I.shape != T.shape:
            continue
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        D = I32 - T32                                  # 真值意义上"应该减掉的东西"
        Dm = np.abs(D).mean(2)
        mask = Dm > 10                                 # 明显反射区
        rows.append((f, I32, T32, R, D, Dm, mask))
    P(f"有效图 {len(rows)} 张\n")

    # ---------- 1. R̂ 低估倍数 ----------
    ratios, dm_in, rm_in = [], [], []
    for f, I32, T32, R, D, Dm, mask in rows:
        if mask.sum() < 1000:
            continue
        dm_in.append(float(Dm[mask].mean()))
        rm_in.append(float(R[mask].mean()))
        ratios.append(dm_in[-1] / max(rm_in[-1], 1e-3))
    P("【1】反射强度与 R̂ 的关系（只在 |I−T|>10 的反射区统计）")
    P(f"  真值残差 |I−T| 均值 : {np.mean(dm_in):6.2f} 灰阶")
    P(f"  模型估计 R̂  均值    : {np.mean(rm_in):6.2f} 灰阶")
    P(f"  R̂ / 真值残差        : {np.mean(rm_in) / np.mean(dm_in):6.1%}  ← 只减掉了这么多")
    P(f"  逐图低估倍数 中位数  : {np.median(ratios):6.2f}×   （p90 {np.percentile(ratios, 90):.2f}×）\n")

    # ---------- 2/3. 各种 oracle 上界 ----------
    P("【2】不同「修正反射层」方式的上界（val，oracle 用真值，只看空间有多大）")
    n = len(rows)
    base_l = np.zeros(n)
    v3_l = np.zeros(n)
    kg_l = np.zeros(n)      # 逐图标量 k*
    kc_l = np.zeros(n)      # 逐图逐通道 k*
    ob_l = np.zeros(n)      # 同族 4 高斯基、逐图最小二乘重拟合
    kstar, kc_star = [], []
    for i, (f, I32, T32, R, D, Dm, mask) in enumerate(rows):
        Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Ic = I32[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Oc = (I32 - R[:, :, None])[CROP:-CROP, CROP:-CROP].astype(np.float64)
        base_l[i] = psnr(Ic, Tc)
        v3_l[i] = psnr(Oc, Tc)

        # 逐图标量 k
        num = float((R[:, :, None] * D).sum())
        den = float(3 * (R * R).sum()) + 1e-9
        k = float(np.clip(num / den, 0, 3))
        kstar.append(k)
        O1 = np.clip(I32 - k * R[:, :, None], 0, 255)
        kg_l[i] = psnr(O1[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc)

        # 逐图逐通道 k
        kc = np.clip((R[:, :, None] * D).sum((0, 1)) / ((R * R).sum() + 1e-9), 0, 3)
        kc_star.append(kc)
        O2 = np.clip(I32 - R[:, :, None] * kc[None, None, :], 0, 255)
        kc_l[i] = psnr(O2[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc)

        # 同族 4 高斯基、逐图最小二乘（v3 架构本身的最佳可能）
        B = basis_of(I32)                                  # (4,H,W)
        Dbar = D.mean(2)
        Bf = B.reshape(4, -1).T                            # (N,4)
        beta, *_ = np.linalg.lstsq(Bf, Dbar.reshape(-1), rcond=None)
        Rr = (beta[:, None, None] * B).sum(0)
        O3 = np.clip(I32 - Rr[:, :, None], 0, 255)
        ob_l[i] = psnr(O3[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc)

    P(f"  输入基线                    : {base_l.mean():7.3f}")
    P(f"  v3 原样（k=1）              : {v3_l.mean():7.3f}  ({v3_l.mean() - base_l.mean():+.3f})")
    P(f"  逐图标量 k*（{np.mean(kstar):.2f}× 平均）   : {kg_l.mean():7.3f}  ({kg_l.mean() - base_l.mean():+.3f})")
    P(f"  逐图逐通道 k_c              : {kc_l.mean():7.3f}  ({kc_l.mean() - base_l.mean():+.3f})")
    P(f"  同族基逐图重拟合（架构上限） : {ob_l.mean():7.3f}  ({ob_l.mean() - base_l.mean():+.3f})")
    P(f"\n  逐图标量 k* 分布：p10 {np.percentile(kstar, 10):.2f} / 中位 {np.median(kstar):.2f} / "
      f"p90 {np.percentile(kstar, 90):.2f}")
    kc_arr = np.array(kc_star)
    P(f"  逐通道 k_c 中位数：B {np.median(kc_arr[:, 0]):.2f} / G {np.median(kc_arr[:, 1]):.2f} / "
      f"R {np.median(kc_arr[:, 2]):.2f}   ← 三通道差异大 = 反射是彩色的，灰阶模型去不干净\n")

    # ---------- 4. 训练集诚实拟合的全局 k ----------
    P("【4】用训练集诚实拟合全局 k（不是用 val 调参），再看 val")
    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))
    num_c = np.zeros(3)
    den = 0.0
    used = 0
    for f in tf:
        I = imread_cn(os.path.join(tin, f))
        T = imread_cn(os.path.join(TGT, f))
        R = imread_gray_u8(os.path.join(CACHE, "train_R", f))
        if I is None or T is None or R is None or I.shape != T.shape:
            continue
        R = R.astype(np.float32) / 5.0
        D = I.astype(np.float32) - T.astype(np.float32)
        num_c += (R[:, :, None] * D).sum((0, 1))
        den += float((R * R).sum()) + 1e-9
        used += 1
    k_g = float(np.clip(num_c.sum() / (3 * den), 0, 3))
    k_c3 = np.clip(num_c / den, 0, 3)
    P(f"  训练集 {used} 张拟合：全局 k={k_g:.3f}；逐通道 k={np.round(k_c3, 3)}")
    kg_train_l, kc_train_l = [], []
    for f, I32, T32, R, D, Dm, mask in rows:
        Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)
        O1 = np.clip(I32 - k_g * R[:, :, None], 0, 255)
        O2 = np.clip(I32 - R[:, :, None] * k_c3[None, None, :], 0, 255)
        kg_train_l.append(psnr(O1[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        kc_train_l.append(psnr(O2[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
    P(f"  val 上：k=1（v3） {v3_l.mean():.3f} / 全局 k_train {np.mean(kg_train_l):.3f} "
      f"({np.mean(kg_train_l) - v3_l.mean():+.3f}) / 逐通道 k_train {np.mean(kc_train_l):.3f} "
      f"({np.mean(kc_train_l) - v3_l.mean():+.3f})")

    # ---------- 5. 逐图明细：最差 10 张 ----------
    P("\n【5】输入最差的 12 张明细")
    P("  文件           输入     v3    k*    k_c(B,G,R)          同族上界   R̂/残差")
    order = np.argsort(base_l)[:12]
    for i in order:
        f = rows[i][0]
        R = rows[i][3]
        D = rows[i][4]
        Dm = rows[i][5]
        mask = rows[i][6]
        rr = Dm[mask].mean() / max(R[mask].mean(), 1e-3) if mask.sum() > 0 else 0
        kc = kc_star[i]
        P(f"  {f:14s} {base_l[i]:6.2f} {v3_l[i]:6.2f} {kstar[i]:5.2f}  "
          f"{kc[0]:.2f},{kc[1]:.2f},{kc[2]:.2f}        {ob_l[i]:6.2f}    {rr:5.2f}×")

    # ---------- 6. 出对比图（val_0024） ----------
    target = "val_0024.jpg"
    idx = [i for i, r in enumerate(rows) if r[0] == target]
    if idx:
        i = idx[0]
        f, I32, T32, R, D, Dm, mask = rows[i]
        # 找反射最强的 512 窗口
        s = 512
        hh, ww = Dm.shape
        best, pos = -1, (0, 0)
        for y in range(0, hh - s + 1, 64):
            for x in range(0, ww - s + 1, 64):
                v = float(Dm[y:y + s, x:x + s].mean())
                if v > best:
                    best, pos = v, (y, x)
        y0, x0 = pos
        k = kstar[i]
        kc = kc_star[i]
        O1 = np.clip(I32 - k * R[:, :, None], 0, 255)
        O2 = np.clip(I32 - R[:, :, None] * kc[None, None, :], 0, 255)
        O3 = np.clip(I32 - R[:, :, None], 0, 255)
        Tp = T32[y0:y0 + s, x0:x0 + s].astype(np.float64)
        panels = [
            (I32, "输入"),
            (T32, "真值"),
            (np.stack([np.clip(R * 5, 0, 255)] * 3, 2), "模型 R̂（×5）"),
            (O3, "v3  I−R̂"),
            (O1, f"标量 k*={k:.1f}"),
            (O2, "逐通道 k_c"),
        ]
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
        canvas = Image.new("RGB", (s * 3 + 20, (s + 34) * 2 + 10), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(panels):
            py = (j // 3) * (s + 34)
            px = (j % 3) * (s + 10)
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(patch), (px, py + 28))
            dr.text((px + 6, py + 4), f"{lb}   {p:.1f} dB", fill="black", font=font)
        path = os.path.join(OUT, "reflection_under.png")
        canvas.save(path)
        P(f"\n对比图：{path}")

    log.close()


if __name__ == "__main__":
    main()
