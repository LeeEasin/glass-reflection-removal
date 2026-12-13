# -*- coding: utf-8 -*-
"""
探针：反射区到底"差在哪"？

做法：用 GT 反推"真实反射区"（仅用于分析，不用于部署），
在该区域内逐项比较输入 I 与真值 T 的差异性质，回答：
  灰度上有系统偏移吗？
  对比度（局部方差）被抬高还是压低？
  梯度幅度、方向有变化吗？
  拉普拉斯（高频）呢？
  频域（径向功率谱）上，差异集中在低频还是高频？

结论写入 结果/审计/reflection_nature.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
N = 80          # 抽样张数（控制耗时）
SIZE = 512      # 缩放到这个边长再算频域


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def radial_spectrum(g):
    """径向平均功率谱，返回 归一化频率 bin 上的 log 功率"""
    g = g - g.mean()
    F = np.fft.fftshift(np.fft.fft2(g))
    P = np.abs(F) ** 2
    h, w = P.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).astype(np.int32)
    nbin = min(cy, cx)
    tot = np.bincount(r.ravel(), P.ravel(), minlength=nbin)
    cnt = np.bincount(r.ravel(), minlength=nbin)
    p = tot[:nbin] / np.maximum(cnt[:nbin], 1)
    return np.log10(p + 1e-9)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(7)
    pick = rng.choice(len(files), size=min(N, len(files)), replace=False)

    log = open(os.path.join(OUT, "reflection_nature.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("反射区 vs 非反射区：输入与真值的差异性质")
    P(f"抽样 {len(pick)} 张，频域在 {SIZE}×{SIZE} 上计算")
    P("=" * 80)

    # 累积：反射区 / 非反射区的各种量
    A = {k: [] for k in [
        "gray_I", "gray_T", "gray_diff",          # 灰度
        "std_I", "std_T", "std_ratio",            # 局部对比度
        "grad_I", "grad_T", "grad_ratio",         # 梯度幅度
        "lap_I", "lap_T", "lap_ratio",            # 拉普拉斯
        "hcorr_grad",                             # 梯度方向一致性
        "iarea",
    ]}
    B = {k: [] for k in ["gray_I", "gray_T", "std_I", "std_T", "grad_I", "grad_T"]}
    # 功率谱：反射区与非反射区各一条，以及 I/T 各自的谱
    spec_r = []
    spec_n = []
    spec_Ir, spec_Tr = [], []
    spec_In, spec_Tn = [], []

    for k, i in enumerate(sorted(pick)):
        f = files[i]
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue

        gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # ---- 真实反射区：|I-T| 明显的位置，稍作膨胀 ----
        d = np.abs(gi - gt)
        m = (d > 8).astype(np.uint8)
        m = cv2.dilate(m, np.ones((7, 7), np.uint8)).astype(bool)
        if m.sum() < 2000:
            continue
        nm = ~m

        # ---- 灰度 ----
        A["gray_I"].append(float(gi[m].mean()))
        A["gray_T"].append(float(gt[m].mean()))
        A["gray_diff"].append(float((gi[m] - gt[m]).mean()))
        B["gray_I"].append(float(gi[nm].mean()))
        B["gray_T"].append(float(gt[nm].mean()))

        # ---- 局部对比度：5x5 局部标准差 ----
        def local_std(g):
            mu = cv2.blur(g, (5, 5))
            return np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - mu * mu, 0))
        si, st = local_std(gi), local_std(gt)
        A["std_I"].append(float(si[m].mean()))
        A["std_T"].append(float(st[m].mean()))
        A["std_ratio"].append(float(si[m].mean() / max(st[m].mean(), 1e-6)))
        B["std_I"].append(float(si[nm].mean()))
        B["std_T"].append(float(st[nm].mean()))

        # ---- 梯度幅度 ----
        def gmag(g):
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            return np.sqrt(gx * gx + gy * gy), gx, gy
        mi, gxi, gyi = gmag(gi)
        mt, gxt, gyt = gmag(gt)
        A["grad_I"].append(float(mi[m].mean()))
        A["grad_T"].append(float(mt[m].mean()))
        A["grad_ratio"].append(float(mi[m].mean() / max(mt[m].mean(), 1e-6)))
        B["grad_I"].append(float(mi[nm].mean()))
        B["grad_T"].append(float(mt[nm].mean()))

        # 梯度方向一致性：夹角余弦
        num = gxi * gxt + gyi * gyt
        den = np.sqrt(gxi ** 2 + gyi ** 2) * np.sqrt(gxt ** 2 + gyt ** 2) + 1e-6
        cosang = num / den
        A["hcorr_grad"].append(float(cosang[m].mean()))

        # ---- 拉普拉斯 ----
        li = cv2.Laplacian(gi, cv2.CV_32F, ksize=3)
        lt = cv2.Laplacian(gt, cv2.CV_32F, ksize=3)
        A["lap_I"].append(float(np.abs(li[m]).mean()))
        A["lap_T"].append(float(np.abs(lt[m]).mean()))
        A["lap_ratio"].append(float(np.abs(li[m]).mean() / max(np.abs(lt[m]).mean(), 1e-6)))

        A["iarea"].append(float(m.mean()))

        # ---- 频域（缩放后算，兼顾速度） ----
        Is = cv2.resize(gi, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        Ts = cv2.resize(gt, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        ms = cv2.resize(m.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(bool)
        if ms.sum() > 500:
            # 差异信号 D = I - T，在反射区内与区外分别算谱
            D = Is - Ts
            spec_r.append(radial_spectrum(np.where(ms, D, D[~ms].mean())))
            spec_Ir.append(radial_spectrum(Is))
            spec_Tr.append(radial_spectrum(Ts))

        if (k + 1) % 20 == 0:
            P(f"  已处理 {k + 1}/{len(pick)} …")

    def m_(key, dic=A):
        v = np.array(dic[key], dtype=np.float64)
        return f"{v.mean():8.2f} ± {v.std():6.2f}"

    P(f"\n有效样本 {len(A['gray_I'])} 张，反射区平均占画面 {np.mean(A['iarea']) * 100:.1f}%")

    P("\n【一、灰度】")
    P(f"  反射区内  输入 {m_('gray_I')}   真值 {m_('gray_T')}   差(I-T) {m_('gray_diff')}")
    P(f"  非反射区  输入 {m_('gray_I', B)}   真值 {m_('gray_T', B)}")
    P("  → 判读：gray_diff 若显著>0，说明反射抬高亮度（加性亮面纱）")

    P("\n【二、局部对比度（5×5 局部标准差）】")
    P(f"  反射区  输入 {m_('std_I')}   真值 {m_('std_T')}   比值 {m_('std_ratio')}")
    P(f"  非反射区 输入 {m_('std_I', B)}   真值 {m_('std_T', B)}")
    P("  → 判读：比值<1 说明反射把局部对比度压低了（雾化）")

    P("\n【三、梯度幅度】")
    P(f"  反射区  输入 {m_('grad_I')}   真值 {m_('grad_T')}   比值 {m_('grad_ratio')}")
    P(f"  非反射区 输入 {m_('grad_I', B)}   真值 {m_('grad_T', B)}")
    P(f"  反射区梯度方向余弦 = {m_('hcorr_grad')}")
    P("  → 判读：比值<1=反射削弱边缘；余弦接近1=反射没改变边缘方向")

    P("\n【四、拉普拉斯（高频能量）】")
    P(f"  反射区  输入 {m_('lap_I')}   真值 {m_('lap_T')}   比值 {m_('lap_ratio')}")

    if spec_r:
        sr = np.mean(np.array(spec_r), axis=0)
        si_ = np.mean(np.array(spec_Ir), axis=0)
        st_ = np.mean(np.array(spec_Tr), axis=0)
        P("\n【五、频域：径向平均功率谱（log10）】")
        P("  频段        输入I     真值T     差异D      I-T")
        for lo, hi, name in [(1, 8, "极低频"), (8, 24, "低频"), (24, 64, "中频"),
                             (64, 128, "中高频"), (128, 250, "高频")]:
            a = si_[lo:hi].mean()
            b = st_[lo:hi].mean()
            c = sr[lo:hi].mean()
            P(f"  {name:6s} {a:9.3f} {b:9.3f} {c:9.3f} {a - b:+8.3f}")

        # 谱斜率（幂律指数）：反射差异是"低频型"还是"高频型"
        xs = np.arange(1, len(sr))
        ys = sr[1:]
        slope = float(np.polyfit(np.log(xs), ys, 1)[0])
        P(f"\n  差异谱的幂律斜率 = {slope:.3f}")
        P("  （-2 附近=自然图像统计；越接近0=越白噪声式的高频；越负=越平滑的低频）")

    log.close()


if __name__ == "__main__":
    main()