# -*- coding: utf-8 -*-
"""
最终管线（v6 = v3 网络 + 块级增益回归 + 门控对比度恢复）的端到端评测

流程（对每张 val 图，全部从原始 blended 图开始，不用任何缓存）：
  1. R̂ = v3(I)                     —— ResNet18 + 传统多尺度高斯基（网络只估反射强度）
  2. O = I − R̂                     —— 传统减法
  3. O' = μ + (O−μ)·g              —— 块级增益回归（纯传统线性回归，系数见 block_gain.npz）
  4. 若 R̂ 的 95 分位 > 25：再门控λ恢复 —— 除法型对比度恢复（λ=0.5, k=21）

对照：输入基线 / v3 原样 / 最终管线。
评测口径与官方一致：PSNR 全通道、四周裁 4 像素。
结果写入 结果/审计/pipeline_final.txt，并出 2 张强反射图的对比图。
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, multiscale_basis, build_reflection
from probe_contrast_restore import contrast_restore
from fit_block_gain import predict_gain, apply_block_gain

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W_V3 = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
W_BG = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\block_gain.npz"
CROP = 4
GATE_P95 = 25.0     # 门控阈值（训练集上定的）
LAM, KCR = 0.5, 21  # 对比度恢复参数


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W_V3, map_location=DEV, weights_only=True))
    net.eval()
    W = dict(np.load(W_BG))          # 块级增益回归系数

    log = open(os.path.join(OUT, "pipeline_final.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 74)
    P("最终管线 v6 端到端评测：v3 网络 + 块级增益回归 + 门控λ（val_300）")
    P("=" * 74)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rows = {k: [] for k in ["base", "v3", "final"]}
    cached = []                       # 留 2 张强反射图出对比图
    for k, f in enumerate(vf):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        h, w = I.shape[:2]
        If = I.astype(np.float32)

        # ---- 1. v3 估计反射层 ----
        gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            R = build_reflection(net(X), Bs, (h, w))[0, 0].cpu().numpy()

        # ---- 2. 传统减法 ----
        O = np.clip(If - R[:, :, None], 0, 255)

        # ---- 3. 块级增益回归（纯传统） ----
        gp, mu = predict_gain(O, R, W)
        O1 = apply_block_gain(O, gp, mu)

        # ---- 4. 门控λ对比度恢复 ----
        p95 = float(np.percentile(R, 95))
        if p95 > GATE_P95:
            O1 = contrast_restore(O1, R, LAM, KCR)

        # ---- 指标（官方口径：四周裁 4、全通道） ----
        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        Ic = I[CROP:-CROP, CROP:-CROP].astype(np.float64)
        rows["base"].append(psnr(Ic, Tc))
        rows["v3"].append(psnr(O[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        rows["final"].append(psnr(O1[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        if len(cached) < 2 and rows["base"][-1] < 22:
            cached.append((f, I, T, O, O1))
        if (k + 1) % 60 == 0:
            P(f"  {k + 1}/{len(vf)} …")

    base = np.array(rows["base"])
    v3 = np.array(rows["v3"])
    fin = np.array(rows["final"])
    d = fin - base
    d3 = v3 - base
    strong = base < 24

    P(f"\n{'=' * 66}")
    P(f"val_300 结果（n={len(base)}，原图端到端）")
    P("=" * 66)
    P(f"  输入基线          : {base.mean():9.3f}")
    P(f"  v3 原样          : {v3.mean():9.3f} ({d3.mean():+.3f})  强档 {d3[strong].mean():+.3f}  "
      f"变差 {int((d3 < -0.1).sum())}")
    P(f"  最终管线 v6      : {fin.mean():9.3f} ({d.mean():+.3f})  强档 {d[strong].mean():+.3f}  "
      f"变差 {int((d < -0.1).sum())}")
    P(f"\n对照（缓存评测，探针 92b）：v3 31.485 / 块级回归+门控λ 31.692")

    # ---- 对比图（2 张强反射图，512 局部） ----
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
    for gi, (f, I, T, O, O1) in enumerate(cached):
        s = 512
        h2, w2 = O.shape[:2]
        # 选反射最强的 512 区域：把 v3 输出转灰度缩到 16×16，最暗格子≈反射最强处
        og = cv2.cvtColor(np.clip(O, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        rsm = cv2.resize(og, (16, 16), interpolation=cv2.INTER_AREA)
        gy, gx = np.unravel_index(np.argmin(rsm), rsm.shape)
        y0 = int(np.clip(gy * h2 / 16 - s // 2, 0, h2 - s))
        x0 = int(np.clip(gx * w2 / 16 - s // 2, 0, w2 - s))
        imgs = [I, T, O, O1]
        labels = ["输入", "真值", "v3（I−R̂）", "最终 v6（+块级增益+门控λ）"]
        Tp = T[y0:y0 + s, x0:x0 + s].astype(np.float64)
        canvas = Image.new("RGB", (s * 4 + 30, s + 70), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (im, lb) in enumerate(zip(imgs, labels)):
            patch = np.clip(im[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8)
            p = psnr(patch.astype(np.float64), Tp)                  # PSNR 与通道顺序无关
            patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)      # 显示时 BGR→RGB
            canvas.paste(Image.fromarray(patch_rgb), (j * (s + 10), 40))
            dr.text((j * (s + 10) + 8, 10), f"{lb}  {p:.1f}dB", fill="black", font=font)
        path = os.path.join(OUT, f"pipeline_final_{gi}.png")
        canvas.save(path)
        P(f"对比图：{path}  ({f})")
    log.close()


if __name__ == "__main__":
    main()
