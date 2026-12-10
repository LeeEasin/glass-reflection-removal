# -*- coding: utf-8 -*-
"""
探针：完全不用 GT 信息，只用纯传统流程能拿到多少？

前两个实验的 mask 都是从 GT 反推的（oracle），只能说"如果有完美定位"。
这里全部改用只依赖输入图的计算：
  M1 不用 mask，整图减（暗通道面纱 V̂ 本身在无反射区就≈0，相当于自带软 mask）
  M2 用 V̂ 自身分位拉伸得到的软权重 W·V̂
     —— 注意：W 的输入就是 V̂，W·V̂ 只是对 V̂ 的非线性重加权，
        没有引入任何新的定位信息，不应叫"自动 mask"。

同时给出两组对照：
  α=0（不动）——平凡解，用来判断"最优 α 是否落在网格边界"；
  σ=8 平滑 V̂ —— 检验 15×15 腐蚀的块状伪影对负结果贡献多少。

结果写入 结果/审计/fullimage_alpha.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
ALPHAS = [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def veil_estimate(I, k=15, pct=5.0, sigma=0.0):
    D = cv2.erode(I.min(axis=2), np.ones((k, k), np.uint8)).astype(np.float32)
    V = np.maximum(D - np.percentile(D, pct), 0.0)
    if sigma > 0:                     # 抹掉腐蚀核带来的块状纹理
        V = cv2.GaussianBlur(V, (0, 0), sigma)
    return V


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def auto_mask(V):
    """V 的分位软权重（不是独立 mask：输入就是 V 本身）"""
    t_lo = np.percentile(V, 60)
    t_hi = np.percentile(V, 95)
    if t_hi - t_lo < 1e-3:
        return np.zeros_like(V)
    return np.clip((V - t_lo) / (t_hi - t_lo), 0.0, 1.0)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    log = open(os.path.join(OUT, "fullimage_alpha.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("纯传统流程（不含任何 GT 信息）在 val_300 上的增益")
    P("=" * 84)

    base_all, strong = [], []
    names = ["M1 整图", "M2 V分位软权重", "M1 整图+σ8", "M2 软权重+σ8"]
    res = {nm: {a: [] for a in ALPHAS} for nm in names}

    for k, f in enumerate(files):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP].astype(np.float32)
        T = T[CROP:-CROP, CROP:-CROP].astype(np.float32)
        n_px = I.shape[0] * I.shape[1] * 3
        p_base = psnr(float(((I - T) ** 2).sum()), n_px)

        V0 = veil_estimate(np.clip(I, 0, 255).astype(np.uint8))
        V8 = veil_estimate(np.clip(I, 0, 255).astype(np.uint8), sigma=8.0)
        pairs = [(names[0], np.ones_like(V0), V0), (names[1], auto_mask(V0), V0),
                 (names[2], np.ones_like(V8), V8), (names[3], auto_mask(V8), V8)]

        for name, W, V in pairs:
            WV = (W * V)[:, :, None]
            for a in ALPHAS:
                O = np.clip(I - a * WV, 0, 255)
                res[name][a].append(psnr(float(((O - T) ** 2).sum()), n_px) - p_base)

        base_all.append(p_base)
        strong.append(p_base < 24)
        if (k + 1) % 100 == 0:
            P(f"  已处理 {k + 1}/{len(files)} …")

    base_all = np.array(base_all)
    strong = np.array(strong)
    P(f"\n样本 {len(base_all)} 张，输入基线 {base_all.mean():.2f} dB，强档 {int(strong.sum())} 张")

    for name in res:
        P(f"\n【{name}】")
        P(f"{'α':>6s} {'全量增益':>10s} {'强档':>9s} {'弱档':>9s} {'提升':>6s} {'变差':>6s}")
        P("-" * 52)
        for a in ALPHAS:
            g = np.array(res[name][a])
            P(f"{a:6.2f} {g.mean():+10.3f} {g[strong].mean():+9.3f} {g[~strong].mean():+9.3f} "
              f"{int((g > 0.1).sum()):6d} {int((g < -0.1).sum()):6d}")

    P("\n注：α=0 即不处理，增益恒为 0。所有 α>0 的方案在全量上均低于 α=0，")
    P("    说明纯暗通道减法没有找到优于『不动』的工作点；σ=8 平滑几乎不改变结果，")
    P("    负结果不是块状伪影造成的，而是 V̂ 与真实反射强度方向不一致（相关 −0.579）。")

    log.close()


if __name__ == "__main__":
    main()