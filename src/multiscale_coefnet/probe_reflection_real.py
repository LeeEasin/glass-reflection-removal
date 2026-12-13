# -*- coding: utf-8 -*-
"""
探针 94：用"当前模型真实输出"重新统计反射去除比例（修正探针 93 的缓存 R 问题）

背景：缓存 val_R 是 uint8 非负存储（clip 到 [0,255]），而模型真实 R 有负值，
      导致探针 93 的"R̂/残差=43%"不可信。本探针现场用模型重算 R（不截断），
      重新回答：
        1. 反射区里 R̂ 实际减掉了多少？
        2. 逐图/逐通道最优缩放 k 是多少（oracle，只看空间）
        3. 这些 oracle 的 PSNR 上界有多大
      并对 val_0024 / val_0064 出 6 格对比图。
输出 结果/审计/reflection_real.txt + reflection_real.png
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, multiscale_basis, build_reflection

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CROP = 4
TARGETS = ("val_0024.jpg", "val_0064.jpg")


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "reflection_real.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("探针 94：用真实（未截断）R 重新统计反射去除比例")
    P("=" * 80)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rec = []
    keep = {}
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        I32 = I.astype(np.float32)
        T32 = T.astype(np.float32)
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()

        D = I32 - T32
        Dm = np.abs(D).mean(2)
        mask = Dm > 10
        O = np.clip(I32 - R[:, :, None], 0, 255)
        Tc = T32[CROP:-CROP, CROP:-CROP].astype(np.float64)
        base_p = psnr(I32[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc)
        v3_p = psnr(O[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc)

        rmean = float(R[mask].mean()) if mask.sum() > 1000 else 0.0
        dmean = float(Dm[mask].mean()) if mask.sum() > 1000 else 0.0
        num = float((R[:, :, None] * D).sum())
        den = float(3 * (R * R).sum()) + 1e-9
        ks = float(np.clip(num / den, 0, 3)) if mask.sum() > 1000 else 1.0
        kc = np.clip((R[:, :, None] * D).sum((0, 1)) / ((R * R).sum() + 1e-9), 0, 3) \
            if mask.sum() > 1000 else np.ones(3)

        Ok = np.clip(I32 - ks * R[:, :, None], 0, 255)
        Oc = np.clip(I32 - R[:, :, None] * kc[None, None, :], 0, 255)
        rec.append(dict(f=f, base=base_p, v3=v3_p,
                        ks_p=psnr(Ok[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc),
                        kc_p=psnr(Oc[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc),
                        dmean=dmean, rmean=rmean, ks=ks, kc=kc,
                        ratio=dmean / max(abs(rmean), 1e-3)))
        if f in TARGETS:
            keep[f] = (I32, T32, R, O, Ok, Oc)
        if (k + 1) % 60 == 0:
            P(f"  {k + 1}/{len(vf)} …")

    base = np.array([r["base"] for r in rec])
    v3 = np.array([r["v3"] for r in rec])
    ks_p = np.array([r["ks_p"] for r in rec])
    kc_p = np.array([r["kc_p"] for r in rec])
    dm = np.array([r["dmean"] for r in rec])
    rm = np.array([r["rmean"] for r in rec])
    ksv = np.array([r["ks"] for r in rec])
    kcv = np.array([r["kc"] for r in rec])

    P("\n【1】反射区统计（只统计 |I−T|>10 的像素）")
    P(f"  真值残差 |I−T| 均值 : {dm.mean():6.2f} 灰阶")
    P(f"  模型 R̂ 均值        : {rm.mean():6.2f} 灰阶（有符号）")
    P(f"  R̂ / 残差           : {rm.mean() / dm.mean():6.1%}")
    P(f"  逐图低估倍数中位     : {np.median(dm / np.maximum(np.abs(rm), 1e-3)):6.2f}×")

    P("\n【2】各种 oracle 上界（val）")
    P(f"  输入基线        : {base.mean():7.3f}")
    P(f"  v3（k=1）       : {v3.mean():7.3f}  ({v3.mean() - base.mean():+.3f})")
    P(f"  逐图 k*         : {ks_p.mean():7.3f}  ({ks_p.mean() - v3.mean():+.3f} 相对 v3)")
    P(f"  逐图逐通道 k_c  : {kc_p.mean():7.3f}  ({kc_p.mean() - v3.mean():+.3f} 相对 v3)")
    P(f"  k* 分布  p10 {np.percentile(ksv, 10):.2f} / 中位 {np.median(ksv):.2f} / p90 {np.percentile(ksv, 90):.2f}")
    P(f"  k_c 中位  B {np.median(kcv[:, 0]):.2f} / G {np.median(kcv[:, 1]):.2f} / R {np.median(kcv[:, 2]):.2f}")

    P("\n【3】输入最差 12 张")
    P("  文件           输入     v3    k*   k_c(B,G,R)      k*上界  k_c上界  R̂/残差")
    order = np.argsort(base)[:12]
    for i in order:
        r = rec[i]
        P(f"  {r['f']:14s} {r['base']:6.2f} {r['v3']:6.2f} {r['ks']:5.2f}  "
          f"{r['kc'][0]:.2f},{r['kc'][1]:.2f},{r['kc'][2]:.2f}    {r['ks_p']:6.2f}  "
          f"{r['kc_p']:6.2f}   {r['ratio']:5.2f}×")

    # ---------- 对比图 ----------
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
    for f, (I32, T32, R, O, Ok, Oc) in keep.items():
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
        # 反射层可视化：有符号，红色=正(要减)，蓝色=负(要加)
        rv = np.clip(R * 5, -128, 127)
        heat = np.zeros((*R.shape, 3), np.uint8)
        heat[..., 2] = np.clip(rv, 0, 127) * 2
        heat[..., 0] = np.clip(-rv, 0, 127) * 2
        Ii = rec[[j for j, r in enumerate(rec) if r["f"] == f][0]]
        Tp = T32[y0:y0 + s, x0:x0 + s].astype(np.float64)
        panels = [
            (I32, "输入"),
            (T32, "真值"),
            (heat, "模型 R̂×5（红=减/蓝=加）"),
            (O, "v3  I−R̂"),
            (Ok, f"标量 k*={Ii['ks']:.1f}（oracle）"),
            (Oc, "逐通道 k_c（oracle）"),
        ]
        canvas = Image.new("RGB", (s * 3 + 20, (s + 34) * 2 + 10), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(panels):
            py = (j // 3) * (s + 34)
            px = (j % 3) * (s + 10)
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr(patch.astype(np.float64), Tp)
            canvas.paste(Image.fromarray(patch), (px, py + 28))
            dr.text((px + 6, py + 4), f"{lb}   {p:.1f} dB", fill="black", font=font)
        path = os.path.join(OUT, "reflection_real_" + f.replace(".jpg", "") + ".png")
        canvas.save(path)
        P(f"\n对比图：{path}")

    log.close()


if __name__ == "__main__":
    main()
