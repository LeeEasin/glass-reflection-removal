# -*- coding: utf-8 -*-
"""
局部对比图：原图 / 自动模式 / 手动涂抹 / 真值

针对用户圈出的两处"深色模糊块"区域做局部放大对比。
手动涂抹用"真实反射区膨胀"模拟（即理想涂抹），按 Demo 的实际逻辑处理：
  涂抹区 R̂ × (1 + 1.2×强度), 强度=0.6 → ×1.72，并强制对比度恢复

输出 结果/审计/manual_compare_zoom.png
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)
from demo_app_v2 import contrast_restore

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"

# (文件名, x, y, w, h) —— 用户圈出的区域
CASES = [
    ("val_0029.jpg", 600, 0, 424, 340),
    ("val_0035.jpg", 580, 0, 444, 340),
]
STRENGTH = 0.6


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


from PIL import Image, ImageDraw, ImageFont

_FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


def lab(img, txt, color=(255, 255, 255)):
    """用 PIL 绘制中文标签（cv2.putText 不支持中文）"""
    h, w = img.shape[:2]
    bar = 40
    canvas = np.zeros((h + bar, w, 3), dtype=np.uint8)
    canvas[bar:] = img
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(_FONT_PATH, 24)
    except Exception:
        font = ImageFont.load_default()
    draw.text((8, 7), txt, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    rows = []
    with torch.no_grad():
        for f, cx, cy, cw, ch in CASES:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()

            # 模拟用户涂抹：真实反射区膨胀（理想涂抹）
            gi = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gt = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mask = cv2.dilate((np.abs(gi - gt) > 8).astype(np.uint8),
                              np.ones((15, 15), np.uint8)).astype(np.float32)
            ms = cv2.GaussianBlur(mask, (0, 0), 5) if mask.sum() > 0 else mask

            # 自动模式
            O_auto = np.clip(If - R[:, :, None], 0, 255)
            p95 = float(np.percentile(R, 95))
            auto_restored = p95 > 25
            if auto_restored:
                O_auto = contrast_restore(O_auto, R, 0.5, 21)

            # 手动涂抹模式（Demo 逻辑：涂抹区放大 + 强制对比度恢复）
            R_m = R * (1.0 + 1.2 * STRENGTH * ms)
            O_man = np.clip(If - R_m[:, :, None], 0, 255)
            O_man = contrast_restore(O_man, R_m, 0.5 * STRENGTH, 21)

            def crop(img):
                a = np.clip(img, 0, 255).astype(np.uint8)
                sub = a[cy:cy + ch, cx:cx + cw]
                return cv2.resize(sub, None, fx=1.45, fy=1.45, interpolation=cv2.INTER_CUBIC)

            cI = crop(If)
            cA = crop(O_auto)
            cM = crop(O_man)
            cT = crop(T)

            p_in = psnr(I[cy:cy + ch, cx:cx + cw], T[cy:cy + ch, cx:cx + cw])
            p_a = psnr(np.clip(O_auto, 0, 255)[cy:cy + ch, cx:cx + cw],
                       T[cy:cy + ch, cx:cx + cw])
            p_m = psnr(np.clip(O_man, 0, 255)[cy:cy + ch, cx:cx + cw],
                       T[cy:cy + ch, cx:cx + cw])

            print(f"{f} 局部 PSNR: 输入 {p_in:.2f}  自动 {p_a:.2f}  手动涂抹 {p_m:.2f}")

            cells = [
                lab(cI, f"{f} 原图  {p_in:.2f}"),
                lab(cA, f"自动模式  {p_a:.2f}", (140, 255, 140)),
                lab(cM, f"手动涂抹  {p_m:.2f}", (255, 200, 140)),
                lab(cT, "真值"),
            ]
            w = min(c.shape[1] for c in cells)
            rows.append(np.hstack([c[:, :w] for c in cells]))

    if rows:
        w = min(r.shape[1] for r in rows)
        grid = np.vstack([r[:, :w] for r in rows])
        imwrite_cn(os.path.join(OUT, "manual_compare_zoom.png"), grid)
        print("已写 manual_compare_zoom.png", grid.shape)


if __name__ == "__main__":
    main()