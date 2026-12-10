# -*- coding: utf-8 -*-
"""
探针：I - T 这个差异，到底能不能被"一个平滑层"解释？

这是"传统减法可行不可行"的决定性问题。
把 D = I - T 按尺度分解：
  D ≈ 低频部分（不同高斯核半径）+ 残差
若小尺度（sigma=8~30）就能解释掉大部分能量，说明反射本质是平滑叠加，
传统低通/暗通道减法方向正确，只是幅度与形状估计不准；
若必须用很大的尺度甚至解释不了，说明反射带纹理，传统减法无解。

同时测"反射区定位"的可分性：
用只依赖输入图的特征做逐像素打分，算 AUC（能否分开反射区/非反射区）。

结论写入 结果/审计/reflection_decompose.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
N = 60
SIGMAS = [2, 4, 8, 16, 32, 64, 128]


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def auc_score(score, label):
    """用秩和公式算 AUC，避免依赖 sklearn"""
    s = score.ravel().astype(np.float64)
    y = label.ravel().astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # 处理并列：用平均秩
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def main():
    files = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(11)
    pick = rng.choice(len(files), size=min(N, len(files)), replace=False)

    log = open(os.path.join(OUT, "reflection_decompose.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("一、I-T 差异能被多平滑的层解释？（决定传统减法有没有理论基础）")
    P("=" * 82)

    # 逐图记录：各尺度模糊后能解释的差异能量比例
    expl = {s: [] for s in SIGMAS}
    resid_std = []      # 剩下解释不了的差异的标准差（灰阶）
    d_energy_share = []  # 差异能量占输入能量的比例

    # 二、定位可分性：各特征的 AUC
    aucs = {k: [] for k in ["暗通道", "亮度", "局部对比度", "梯度", "饱和度", "高频能量"]}

    for k, i in enumerate(sorted(pick)):
        f = files[i]
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        If = I.astype(np.float32)
        Tf = T.astype(np.float32)
        gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)

        D = If - Tf                       # 三通道差异
        tot = float((D * D).sum())
        if tot < 1e-6:
            continue
        d_energy_share.append(tot / float((Tf * Tf).sum()))

        # ---- 各尺度：用高斯模糊后的 D 解释原 D ----
        for s in SIGMAS:
            Ds = np.stack([cv2.GaussianBlur(D[:, :, c], (0, 0), s) for c in range(3)], axis=2)
            # 最优比例因子：使 ||D - a*Ds|| 最小 → a = <D,Ds>/<Ds,Ds>
            a = float((D * Ds).sum() / max((Ds * Ds).sum(), 1e-9))
            r = D - a * Ds
            expl[s].append(1.0 - float((r * r).sum()) / tot)

        # 最大尺度仍解释不掉的部分
        Ds = np.stack([cv2.GaussianBlur(D[:, :, c], (0, 0), SIGMAS[-1]) for c in range(3)], axis=2)
        a = float((D * Ds).sum() / max((Ds * Ds).sum(), 1e-9))
        resid_std.append(float((D - a * Ds).std()))

        # ---- 定位可分性 ----
        label = np.abs(gi - gt) > 8
        if label.sum() < 2000:
            continue

        dark = cv2.erode(I.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float32)
        mu = cv2.blur(gi, (9, 9))
        lstd = np.sqrt(np.maximum(cv2.blur(gi * gi, (9, 9)) - mu * mu, 0))
        gx = cv2.Sobel(gi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gi, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        sat = cv2.cvtColor(I, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
        hp = np.abs(gi - cv2.GaussianBlur(gi, (0, 0), 3))

        # 步长 4 抽样，加速 AUC 计算
        sl = (slice(None, None, 4), slice(None, None, 4))
        for name, sc in [("暗通道", dark[sl]), ("亮度", gi[sl]), ("局部对比度", lstd[sl]),
                         ("梯度", gmag[sl]), ("饱和度", sat[sl]), ("高频能量", hp[sl])]:
            aucs[name].append(auc_score(sc, label[sl]))

        if (k + 1) % 20 == 0:
            P(f"  已处理 {k + 1}/{len(pick)} …")

    P(f"\n有效样本 {len(d_energy_share)} 张")
    P(f"差异能量占输入能量 = {np.mean(d_energy_share) * 100:.2f}%（即反射只占画面能量的百分之几）")

    P("\n各尺度高斯模糊成分能解释的差异能量比例：")
    P(f"{'sigma':>6s} {'解释比例':>10s} {'剩余标准差':>11s}")
    P("-" * 32)
    for s in SIGMAS:
        v = np.array(expl[s])
        P(f"{s:6d} {v.mean() * 100:9.1f}% {'':>3s}")

    P(f"\n用 sigma={SIGMAS[-1]} 后仍剩下的差异标准差 = {np.mean(resid_std):.2f} 灰阶")

    P("\n" + "=" * 82)
    P("二、反射区能否只靠输入图定位？（逐像素 AUC，0.5=瞎猜，1.0=完美）")
    P("=" * 82)
    P(f"{'特征':12s} {'AUC':>8s} {'标准差':>8s}")
    P("-" * 32)
    for name in aucs:
        v = np.array(aucs[name])
        P(f"{name:12s} {v.mean():8.3f} {v.std():8.3f}")

    log.close()


if __name__ == "__main__":
    main()