# -*- coding: utf-8 -*-
"""
诊断：v3 留下的"深色模糊块"是不是"对比度没恢复"？

物理背景：
  加法模型  I = T + R        → 减掉 R 即可
  雾化模型  I = T·t + A(1-t) → 必须同时 (a) 去偏置 (b) 除以 t 恢复对比度
  真实反射更接近后者：反射像一层"雾"，把透射层的对比度压低了。

v3 只做了减法，所以亮度可能对了，但对比度仍是"雾中"的水平。

诊断方法：把图切成 15×15 的块，在反射区内逐块比较
  对比度比值 = std(v3输出) / std(真值)
  亮度差值  = mean(v3输出) - mean(真值)
若对比度比值显著 <1（尤其低分位），说明确实存在"对比度没恢复"。

结论写入 结果/审计/contrast_gap.txt
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
K = 15


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "contrast_gap.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("诊断：反射区内 v3 输出的对比度是否低于真值")
    P(f"逐 {K}×{K} 块统计，只算反射区内的块")
    P("=" * 80)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    ratio_all = []       # std(O)/std(T)
    bright_all = []      # mean(O)-mean(T)
    ratio_in = []        # std(I)/std(T)  输入的对比度
    worst = []

    with torch.no_grad():
        for f in vf:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
            O = np.clip(If - R[:, :, None], 0, 255)

            gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            og = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            m = (np.abs(gi - gt) > 8)

            h, w = gi.shape
            bh, bw = h // K, w // K
            for by in range(bh):
                for bx in range(bw):
                    ys, ye = by * K, (by + 1) * K
                    xs, xe = bx * K, (bx + 1) * K
                    if m[ys:ye, xs:xe].mean() < 0.6:      # 只算反射区占比高的块
                        continue
                    st = float(gt[ys:ye, xs:xe].std())
                    so = float(og[ys:ye, xs:xe].std())
                    si = float(gi[ys:ye, xs:xe].std())
                    if st < 3.0:                          # 真值本身几乎无纹理，跳过
                        continue
                    ratio_all.append(so / st)
                    ratio_in.append(si / st)
                    bright_all.append(float(og[ys:ye, xs:xe].mean() - gt[ys:ye, xs:xe].mean()))
                    if so / st < 0.6:
                        worst.append((so / st, f, bx * K, by * K,
                                      float(og[ys:ye, xs:xe].mean() - gt[ys:ye, xs:xe].mean())))

    r = np.array(ratio_all)
    ri = np.array(ratio_in)
    b = np.array(bright_all)

    P(f"\n共 {len(r)} 个反射区块")
    P(f"\n【对比度比值 std(O)/std(T)】")
    P(f"  均值 {r.mean():.3f}   中位 {np.median(r):.3f}")
    P(f"  分位：5% {np.percentile(r, 5):.3f} / 25% {np.percentile(r, 25):.3f} / "
      f"50% {np.percentile(r, 50):.3f} / 75% {np.percentile(r, 75):.3f}")
    P(f"  对比度严重丢失(<0.6)的块：{int((r < 0.6).sum())} 个，占 {(r < 0.6).mean() * 100:.1f}%")
    P(f"  对比度丢失(0.6~0.8)的块：{int(((r >= 0.6) & (r < 0.8)).sum())} 个")
    P(f"  正常(>=0.9)的块：{int((r >= 0.9).sum())} 个")

    P(f"\n【输入对比度 std(I)/std(T) 作对照】")
    P(f"  均值 {ri.mean():.3f}  中位 {np.median(ri):.3f}")
    P(f"  → v3 把对比度从 {ri.mean():.3f} 提升到 {r.mean():.3f}（真值=1.0）")

    P(f"\n【亮度偏差 mean(O)-mean(T)】")
    P(f"  均值 {b.mean():+.2f}   中位 {np.median(b):+.2f}")
    P(f"  偏暗(<-3)的块 {int((b < -3).sum())} 个，偏亮(>3)的块 {int((b > 3).sum())} 个")

    P(f"\n【对比度最差的 10 个块】")
    P(f"{'比值':>6s} {'文件':16s} {'位置':>12s} {'亮度差':>8s}")
    for ratio, f, x, y, br in sorted(worst)[:10]:
        P(f"{ratio:6.2f} {f:16s} ({x:4d},{y:4d}) {br:+8.1f}")

    P("\n判读：")
    P("  若对比度比值中位数明显 <1 且低分位很低 → 存在'雾化未恢复'，需要除法型校正")
    P("  若亮度偏差接近 0 但对比度缺失 → 单纯提亮无效（这解释了前面两个方案为什么失败）")

    log.close()


if __name__ == "__main__":
    main()