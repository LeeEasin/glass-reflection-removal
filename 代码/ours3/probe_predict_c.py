# -*- coding: utf-8 -*-
"""
探针：能不能只用"输入图的全局统计"预测出最优亮度校正量 c？

背景：oracle 仿射（O=a*I+b）在 val_300 上能 +1.04 dB 且 0 张变差，
但 c 的标准差 4.75，固定值一定互相抵消（实测最好只有 +0.04）。
所以要逐图预测 c。

这里先用最传统的手段：6 个全局统计量 + 线性回归（不用深度网络），
在训练集上拟合，再拿到 val_300 上测。

  c = mean(I) - mean(T)   ← 训练时用 GT 算，部署时靠回归预测

结果写入 结果/审计/predict_c.txt
"""
import os
import numpy as np
import cv2

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
CROP = 4
N_TRAIN = 600


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def features(I):
    """6 个只用输入图就能算的全局特征"""
    f = I.astype(np.float32)
    g = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(I, cv2.COLOR_BGR2HSV).astype(np.float32)
    dark = cv2.erode(I.min(axis=2), np.ones((15, 15), np.uint8)).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.array([
        g.mean(),                              # 亮度
        g.std(),                               # 对比度
        float(np.percentile(dark, 5)),          # 暗通道低分位
        float(dark.mean()),
        hsv[:, :, 1].mean(),                   # 饱和度
        float(np.sqrt(gx * gx + gy * gy).mean()),  # 平均梯度
    ], dtype=np.float64)


def main():
    log = open(os.path.join(OUT, "predict_c.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("用 6 个全局统计量线性回归预测最优亮度校正 c")
    P("=" * 84)

    # ---------- 训练集（随机抽样，避免只取前 N 张带来的顺序偏差） ----------
    all_t = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(2026)
    pick = rng.choice(len(all_t), size=min(N_TRAIN, len(all_t)), replace=False)
    tfiles = [all_t[i] for i in sorted(pick)]
    X, y = [], []
    for f in tfiles:
        I = imread_cn(os.path.join(TIN, f))
        T = imread_cn(os.path.join(TGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        X.append(features(I))
        y.append(float(I.astype(np.float64).mean() - T.astype(np.float64).mean()))
    X, y = np.array(X), np.array(y)
    P(f"\n训练样本 {len(y)} 张，c 均值 {y.mean():.2f}，标准差 {y.std():.2f}")

    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xn = (X - mu) / sd
    # 闭环解（带 L2）
    lam = 1.0
    A = Xn.T @ Xn + lam * np.eye(Xn.shape[1])
    w = np.linalg.solve(A, Xn.T @ y)
    b = y.mean() - (Xn @ w).mean()
    pred_tr = Xn @ w + b
    r_tr = float(np.corrcoef(pred_tr, y)[0, 1])
    mae_tr = float(np.abs(pred_tr - y).mean())
    P(f"训练集拟合：相关 {r_tr:.3f}，MAE {mae_tr:.2f} 灰阶")

    # ---------- val ----------
    vfiles = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    res_pred, res_oracle, base_all, c_true, c_pred = [], [], [], [], []
    aux = []
    for f in vfiles:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I = I[CROP:-CROP, CROP:-CROP]
        T = T[CROP:-CROP, CROP:-CROP]
        If, Tf = I.astype(np.float64), T.astype(np.float64)
        n = If.size
        sse0 = float(((If - Tf) ** 2).sum())
        p0 = psnr(sse0, n)

        ct = float(If.mean() - Tf.mean())        # oracle
        cp = float(((features(I) - mu) / sd) @ w + b)   # 预测

        p_or = psnr(float(((np.clip(If - ct, 0, 255) - Tf) ** 2).sum()), n)
        p_pr = psnr(float(((np.clip(If - cp, 0, 255) - Tf) ** 2).sum()), n)

        base_all.append(p0)
        res_oracle.append(p_or - p0)
        res_pred.append(p_pr - p0)
        c_true.append(ct)
        c_pred.append(cp)
        aux.append((sse0, float((If - Tf).sum()), n, p0))

    base_all = np.array(base_all)
    res_oracle, res_pred = np.array(res_oracle), np.array(res_pred)
    c_true, c_pred = np.array(c_true), np.array(c_pred)
    strong = base_all < 24

    P(f"\nval_300：输入基线 {base_all.mean():.2f} dB")
    P(f"c 真值 均值 {c_true.mean():.2f}，标准差 {c_true.std():.2f}")
    P(f"c 预测 均值 {c_pred.mean():.2f}，标准差 {c_pred.std():.2f}")
    P(f"c 预测与真值的相关 = {float(np.corrcoef(c_pred, c_true)[0, 1]):.3f}，"
      f"MAE = {float(np.abs(c_pred - c_true).mean()):.2f} 灰阶")

    P(f"\n{'方案':26s} {'全量':>9s} {'强档':>9s} {'弱档':>9s} {'提升':>6s} {'变差':>6s}")
    P("-" * 70)
    P(f"{'c 用真值 (oracle)':26s} {res_oracle.mean():+9.3f} {res_oracle[strong].mean():+9.3f} "
      f"{res_oracle[~strong].mean():+9.3f} {int((res_oracle > 0.1).sum()):6d} "
      f"{int((res_oracle < -0.1).sum()):6d}")
    P(f"{'c 用回归预测':26s} {res_pred.mean():+9.3f} {res_pred[strong].mean():+9.3f} "
      f"{res_pred[~strong].mean():+9.3f} {int((res_pred > 0.1).sum()):6d} "
      f"{int((res_pred < -0.1).sum()):6d}")

    # 截断版本：把预测值压到保守范围
    P("\n对预测值做保守截断（避免域偏移导致减太多）：")
    # SSE(c) = SSE(0) - 2c*Σ(I-T) + c²*n，用代数式算，不重复读图
    for lo, hi in [(0, 2), (0, 3), (0, 4), (-1, 3)]:
        cp = np.clip(c_pred, lo, hi)
        g = [psnr(sse0 - 2 * c * d + c * c * n, n) - p0
             for c, (sse0, d, n, p0) in zip(cp, aux)]
        g = np.array(g)
        P(f"  截断到 [{lo},{hi}]：全量 {g.mean():+.3f}  强档 {g[strong].mean():+.3f}  "
          f"弱档 {g[~strong].mean():+.3f}  提升 {int((g > 0.1).sum()):3d} 变差 {int((g < -0.1).sum()):3d}")

    # 门控策略：只在预测 c 足够大时才动手，幅度固定（避免幅度误差）
    P("\n门控策略：c_pred > 阈值 才减，减的幅度固定为 1.0 / 1.5 / 2.0")
    P(f"{'阈值':>6s} {'幅度':>5s} {'选中':>5s} {'全量':>8s} {'强档':>8s} {'变差':>6s}")
    P("-" * 48)
    for th in [1.0, 1.5, 2.0, 2.5, 3.0]:
        for amp in [1.0, 1.5, 2.0]:
            g = []
            for cp, (sse0, d, n, p0) in zip(c_pred, aux):
                c = amp if cp > th else 0.0
                g.append(psnr(sse0 - 2 * c * d + c * c * n, n) - p0)
            g = np.array(g)
            P(f"{th:6.1f} {amp:5.1f} {int((c_pred > th).sum()):5d} {g.mean():+8.3f} "
              f"{g[strong].mean():+8.3f} {int((g < -0.1).sum()):6d}")

    log.close()


if __name__ == "__main__":
    main()