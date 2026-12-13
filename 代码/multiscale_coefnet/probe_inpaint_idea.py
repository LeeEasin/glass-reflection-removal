# -*- coding: utf-8 -*-
"""
评估用户提出的想法：反射区内部像素难预测 → 假设区内无大突变 → 用边缘向内推断

必须先回答三个问题，否则想法无法落地：
  Q1 真值 T 在反射区内部是否真的平滑？（若内部有真实物体边缘，填充必糊）
  Q2 反射区内部还剩下多少可用信息？（I = T + R 是加性，信息没丢，只是偏了）
  Q3 纯填充（丢弃内部）vs 保留 I（只校正偏移），哪个更好？面积变大时如何变化？

实验方案（反射区 M 由 GT 反推，仅用于分析）：
  P0 直接用 I（基线）
  P1 cv2.inpaint 从边界填充整个反射区（完全丢弃内部信息）
  P2 大尺度低通填充（"假设区内平滑"的极限版本）
  P3 I 减去最优平滑层（保留内部细节，只校正低频）
  P4 先 P3 再对残余做边界填充

并按反射区面积分档，检验"面积越大越难"这个直觉是否成立。

结论写入 结果/审计/inpaint_idea.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
N = 100
CROP = 4


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def gmag(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(41)
    pick = rng.choice(len(files), size=min(N, len(files)), replace=False)

    log = open(os.path.join(OUT, "inpaint_idea.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("评估'反射区内部用边缘推断填充'这个想法")
    P("=" * 84)

    # Q1 数据：T 在反射区内 / 非反射区内的梯度
    g_in, g_out, g_ratio = [], [], []
    # 各方案增益
    res = {k: [] for k in ["P1", "P2", "P3", "P4"]}
    base_all, area_all = [], []

    for k, i in enumerate(sorted(pick)):
        f = files[i]
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)

        m = (np.abs(gi - gt) > 8).astype(np.uint8)
        m = cv2.dilate(m, np.ones((9, 9), np.uint8))
        area = float(m.mean())
        if area < 0.02:
            continue
        mb = m.astype(bool)

        # ---- Q1：真值 T 在两个区域的梯度 ----
        tg = gmag(gt)
        g_in.append(float(tg[mb].mean()))
        g_out.append(float(tg[~mb].mean()))
        g_ratio.append(float(tg[mb].mean() / max(tg[~mb].mean(), 1e-6)))

        n = I.size
        p0 = psnr(float(((I.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)

        # ---- P1：OpenCV Telea 填充整个反射区 ----
        O1 = cv2.inpaint(I, m, 7, cv2.INPAINT_TELEA)
        p1 = psnr(float(((O1.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)

        # ---- P2：大尺度低通填充（只保留区内极低频）----
        O2 = I.copy()
        for c in range(3):
            ch = I[:, :, c].astype(np.float32)
            blurred = cv2.GaussianBlur(ch, (0, 0), 40)
            ch[mb] = blurred[mb]
            O2[:, :, c] = ch
        p2 = psnr(float(((O2.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)

        # ---- P3：I 减去最优平滑层（保留内部细节）----
        # 平滑层 = 大尺度模糊的 (I - T) 的近似；部署时用 I 自身低频代理
        # 这里用 oracle 形式：用最优 sigma 的低通 I 作反射代理，系数闭式解
        best_p3, best_resid = -1, None
        for sig in (8, 16, 32, 64):
            base_i = I.astype(np.float32)
            V = np.stack([cv2.GaussianBlur(base_i[:, :, c], (0, 0), sig) for c in range(3)], axis=2)
            # 只减反射区内的低频，系数用 oracle
            Vm = V * m[:, :, None]
            D = base_i - T.astype(np.float32)
            a = float((Vm * D).sum() / max((Vm * Vm).sum(), 1e-9))
            O3 = np.clip(base_i - a * Vm, 0, 255)
            p3 = psnr(float(((O3.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)
            if p3 > best_p3:
                best_p3 = p3
                best_resid = O3.astype(np.uint8)

        # ---- P4：P3 后再对区内做边界填充 ----
        O4 = cv2.inpaint(best_resid, m, 5, cv2.INPAINT_TELEA)
        p4 = psnr(float(((O4.astype(np.float64) - T.astype(np.float64)) ** 2).sum()), n)

        base_all.append(p0)
        area_all.append(area)
        res["P1"].append(p1 - p0)
        res["P2"].append(p2 - p0)
        res["P3"].append(best_p3 - p0)
        res["P4"].append(p4 - p0)

        if (k + 1) % 25 == 0:
            P(f"  已处理 {k + 1}/{len(pick)} …")

    base_all = np.array(base_all)
    area_all = np.array(area_all)

    P(f"\n有效样本 {len(base_all)} 张，输入基线 {base_all.mean():.2f} dB")
    P(f"反射区平均面积 {area_all.mean() * 100:.1f}%，最大 {area_all.max() * 100:.1f}%")

    P("\n" + "-" * 70)
    P("Q1 真值 T 在反射区内是否平滑？（用户的假设是否成立）")
    P("-" * 70)
    P(f"  T 的梯度：反射区内 {np.mean(g_in):.2f}   非反射区 {np.mean(g_out):.2f}   "
      f"比值 {np.mean(g_ratio):.2f}")
    P("  判读：比值 >1 说明反射区内真实图像细节更多（假设不成立）；<1 说明区内确实更平（假设成立）")

    P("\n" + "-" * 70)
    P("Q3 各方案增益（相对直接用 I）")
    P("-" * 70)
    names = {"P1": "Telea 边界填充（丢弃内部）",
             "P2": "大尺度低通填充（假设区内平滑）",
             "P3": "减最优平滑层（保留细节）",
             "P4": "P3 + 边界填充"}
    P(f"{'方案':28s} {'全量':>9s} {'提升张数':>8s} {'变差张数':>8s}")
    P("-" * 60)
    for kk in ["P1", "P2", "P3", "P4"]:
        v = np.array(res[kk])
        P(f"{names[kk]:28s} {v.mean():+9.3f} {int((v > 0.1).sum()):8d} {int((v < -0.1).sum()):8d}")

    P("\n" + "-" * 70)
    P("面积分档：反射区越大是不是越难？（检验直觉）")
    P("-" * 70)
    qs = np.percentile(area_all, [33, 67])
    for lo, hi, nm in [(0, qs[0], "小"), (qs[0], qs[1], "中"), (qs[1], 1.1, "大")]:
        sel = (area_all >= lo) & (area_all < hi)
        if sel.sum() == 0:
            continue
        P(f"  面积{nm}（{int(sel.sum())}张，{area_all[sel].mean() * 100:.0f}%）："
          f"P1 {np.array(res['P1'])[sel].mean():+.3f}  "
          f"P2 {np.array(res['P2'])[sel].mean():+.3f}  "
          f"P3 {np.array(res['P3'])[sel].mean():+.3f}  "
          f"P4 {np.array(res['P4'])[sel].mean():+.3f}")

    log.close()


if __name__ == "__main__":
    main()