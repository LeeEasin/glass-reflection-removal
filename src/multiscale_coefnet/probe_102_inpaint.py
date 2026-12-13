# -*- coding: utf-8 -*-
"""
探针 102：传统逐像素"补"——用 v5b 的反射图做 mask，做传统图像修复（inpainting）

背景：用户质疑"传统方法难道不能逐像素补？"
  传统确实有逐像素补法：Telea / Navier-Stokes / PatchMatch / Criminisi 纹理合成。
  它们不是"生成"，而是"从本图其他地方插值或抄块"。

做法（20 张三档抽样的 val 图）：
  1. v5b 推理得到 O（已减反射）和 R̂
  2. mask = |R̂| > 阈值（扫 p70/p80/p90）
  3. cv2.inpaint(O, mask, r, TELEA)，半径 3/7
  4. 对比 v5b 原样、纯 inpaint（不先减反射）
输出 结果/审计/inpaint_try.txt
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, imread_cn, multiscale_basis, VIN, VGT
from coefnet_v5_train import CorrNet, psnr_ab

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
CROP = 4
N = 20


def main():
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v3.pth"),
                                    map_location=DEV, weights_only=True))
    net3.eval()
    corr = CorrNet().to(DEV)
    corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                    map_location=DEV, weights_only=True))
    corr.eval()

    log = open(os.path.join(OUT, "inpaint_try.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 70)
    P("探针 102：传统逐像素补（Telea 修复）")
    P("=" * 70)

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    tmp = []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        tmp.append((psnr_ab(I[4:-4, 4:-4].astype(np.float64),
                            T[4:-4, 4:-4].astype(np.float64)), f))
    tmp.sort()
    pick = [f for _, f in tmp[:10]] + [f for _, f in tmp[-10:]]

    res = {"base": [], "v5b": [], "v5b_ip3": [], "v5b_ip7": [],
           "raw_ip3": [], "raw_ip7": []}
    masks = {70: [], 80: [], 90: []}
    for k, f in enumerate(pick):
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        h, w = I.shape[:2]
        I32 = I.astype(np.float32)
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            a = net3(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            d = corr(X)
            du = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
            du = du.view(1, 3, 4, h, w)
            R = ((au[:, None] + du) * Bs[:, None]).sum(2)[0].mean(0).cpu().numpy()
        O5 = np.clip(I32 - R[:, :, None], 0, 255).astype(np.uint8)

        Tc = T[CROP:-CROP, CROP:-CROP].astype(np.float64)
        res["base"].append(psnr_ab(I32[CROP:-CROP, CROP:-CROP], Tc))
        res["v5b"].append(psnr_ab(O5[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))

        aR = np.abs(R)
        for q in masks:
            masks[q].append(float((aR > np.percentile(aR, q)).mean()))

        for pct in (80,):
            mask = (aR > np.percentile(aR, pct)).astype(np.uint8) * 255
            ip3 = cv2.inpaint(O5, mask, 3, cv2.INPAINT_TELEA)
            ip7 = cv2.inpaint(O5, mask, 7, cv2.INPAINT_TELEA)
            raw3 = cv2.inpaint(I, mask, 3, cv2.INPAINT_TELEA)
            raw7 = cv2.inpaint(I, mask, 7, cv2.INPAINT_TELEA)
            res["v5b_ip3"].append(psnr_ab(ip3[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
            res["v5b_ip7"].append(psnr_ab(ip7[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
            res["raw_ip3"].append(psnr_ab(raw3[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
            res["raw_ip7"].append(psnr_ab(raw7[CROP:-CROP, CROP:-CROP].astype(np.float64), Tc))
        if (k + 1) % 5 == 0:
            P(f"  {k + 1}/{len(pick)} …")

    P(f"\n{len(pick)} 张（难 10 + 易 10）：")
    for key, nm in [("base", "输入基线"), ("v5b", "v5b 原样"),
                    ("v5b_ip3", "v5b + Telea(r=3)"), ("v5b_ip7", "v5b + Telea(r=7)"),
                    ("raw_ip3", "原图直接 Telea(r=3)"), ("raw_ip7", "原图直接 Telea(r=7)")]:
        P(f"  {nm:22s}: {np.mean(res[key]):7.3f}")
    P(f"\nmask 覆盖：p70 {np.mean(masks[70]):.1%} / p80 {np.mean(masks[80]):.1%} / "
      f"p90 {np.mean(masks[90]):.1%}")
    log.close()


if __name__ == "__main__":
    main()
