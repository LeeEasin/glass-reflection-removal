# -*- coding: utf-8 -*-
"""
诊断：v3 输出为什么会出现"反射区变深"？

在真实反射区（|I-T|>8）内比较三者的像素统计：
  输入 I / v3 输出 O / 真值 T
重点看：
  1. O 是否系统性暗于 T（均值差）
  2. 暗多少、在哪些图上最严重
  3. 减过量 Δ = (I - O) - (I - T) = T - O 的分布
  4. 局部对比度是否被压掉（"一块深色"往往是对比度丢失）

结论写入 结果/审计/v3_dark_diagnose.txt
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
CROP = 4


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "v3_dark_diagnose.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 82)
    P("v3 输出'反射区变深'的量化诊断")
    P("=" * 82)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rows = []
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
            m = np.abs(gi - gt) > 8
            if m.sum() < 2000:
                continue

            o_g = cv2.cvtColor(O.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            # 反射区内三项均值
            mi, mt, mo = float(gi[m].mean()), float(gt[m].mean()), float(o_g[m].mean())
            # 局部对比度（5x5 std）
            def lstd(g):
                mu = cv2.blur(g, (5, 5))
                return np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - mu * mu, 0))
            ci, ct, co = float(lstd(gi)[m].mean()), float(lstd(gt)[m].mean()), float(lstd(o_g)[m].mean())

            Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
            Oc = O[CROP:-CROP, CROP:-CROP].astype(np.float64)
            n = Ic.size
            p0 = 99.0 if ((Ic - Tc) ** 2).sum() <= 1e-9 else 10 * np.log10(255.0 ** 2 * n / ((Ic - Tc) ** 2).sum())
            p1 = 99.0 if ((Oc - Tc) ** 2).sum() <= 1e-9 else 10 * np.log10(255.0 ** 2 * n / ((Oc - Tc) ** 2).sum())

            rows.append({
                "f": f, "p0": p0, "p1": p1,
                "I": mi, "T": mt, "O": mo,
                "over": mi - mo - (mi - mt),     # = T - O，正数表示减过头
                "ci": ci, "ct": ct, "co": co,
                "area": float(m.mean()),
            })

    over = np.array([r["over"] for r in rows])
    P(f"\n样本 {len(rows)} 张（含明显反射）")
    P(f"\n反射区内平均灰度：输入 {np.mean([r['I'] for r in rows]):.2f}  "
      f"真值 {np.mean([r['T'] for r in rows]):.2f}  v3输出 {np.mean([r['O'] for r in rows]):.2f}")
    P(f"减过量 (T - O)：均值 {over.mean():+.2f} 灰阶，标准差 {over.std():.2f}")
    P(f"  减过头的图 {int((over > 1).sum())} 张，减不够的 {int((over < -1).sum())} 张")

    P(f"\n反射区局部对比度：输入 {np.mean([r['ci'] for r in rows]):.2f}  "
      f"真值 {np.mean([r['ct'] for r in rows]):.2f}  v3输出 {np.mean([r['co'] for r in rows]):.2f}")

    P("\n减过最严重的 8 张：")
    P(f"{'文件':14s} {'PSNR':>14s} {'减过量':>8s} {'输入暗?':>8s}")
    for r in sorted(rows, key=lambda x: -x["over"])[:8]:
        P(f"{r['f']:14s} {r['p0']:6.2f}->{r['p1']:6.2f} {r['over']:+8.2f} "
          f"{'是' if r['p0'] > 35 else '':>8s}")

    P("\nPSNR 高(>35)的'干净图'单独统计：")
    clean = [r for r in rows if r["p0"] > 35]
    if clean:
        P(f"  {len(clean)} 张，平均减过量 {np.mean([r['over'] for r in clean]):+.2f} 灰阶，"
          f"平均 PSNR {np.mean([r['p0'] for r in clean]):.1f} -> {np.mean([r['p1'] for r in clean]):.1f}")
    cleanest = [r for r in rows if r["p0"] > 45]
    if cleanest:
        P(f"  其中 PSNR>45 的 {len(cleanest)} 张：平均减过量 {np.mean([r['over'] for r in cleanest]):+.2f}")

    P("\n判读：减过量 > 0 且数值接近 2~4，说明网络把整块压暗了，")
    P("      这正是用户看到的'深色区域'")

    log.close()


if __name__ == "__main__":
    main()