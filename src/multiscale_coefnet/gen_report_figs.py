# -*- coding: utf-8 -*-
"""生成实验报告需要的插图：R̂ 热图、oracle 曲线、方法对比柱状图、风格转换四联"""
import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet"
sys.path.insert(0, HERE)
from coefnet_v3_train import imread_cn
from demo_app_v2 import infer_R, make_heat
import stage4_fengge as F4

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
FIG = r"D:\数字图像处理大作业\反射去除\报告\图"
os.makedirs(FIG, exist_ok=True)


def save_bgr(path, img):
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(path)


def fig_r_heat():
    """输入 + 反射层热图（val_0024，缩放后并排）"""
    I = imread_cn(os.path.join(ROOT, "val_300_blended", "val_300", "blended", "val_0024.jpg"))
    Rc, _ = infer_R(I, 0.7)
    heat_rgb = make_heat(Rc)                       # RGB
    s = 640
    left = cv2.resize(I, (s, s))
    right = cv2.resize(cv2.cvtColor(heat_rgb, cv2.COLOR_RGB2BGR), (s, s))
    canvas = np.zeros((s, s * 2 + 12, 3), np.uint8)
    canvas[:, :s] = left
    canvas[:, s + 12:] = right
    save_bgr(os.path.join(FIG, "fig_r_heat.png"), canvas)
    print("ok fig_r_heat")


def fig_oracle():
    """网格分辨率 vs oracle 上限"""
    g = ["1/4\n(256px)", "1/8\n(128px)", "1/16\n(64px)", "1/32\n(32px)"]
    v = [33.219, 34.855, 36.246, 37.293]
    plt.figure(figsize=(6, 3.6))
    plt.plot(g, v, "o-", label="同族基 oracle（用真值逐块最优）")
    plt.axhline(32.365, color="tab:red", ls="--", label="v5b 实测 32.37")
    plt.ylabel("PSNR (dB)")
    plt.xlabel("系数网格分辨率（每块像素数）")
    plt.ylim(30, 38.5)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_oracle.png"), dpi=200)
    plt.close()
    print("ok fig_oracle")


def fig_bar():
    """同一 val_300 口径的方法对比"""
    names = ["v3\n(灰阶)", "v5b\n(彩色修正)", "v5c\n(+锐基)", "SOTA\n(RdNafNet)"]
    vals = [31.511, 32.365, 32.706, 36.169]
    plt.figure(figsize=(6.2, 3.6))
    bars = plt.bar(names, vals, color=["#9bb", "#7aa", "#3a7", "#c66"])
    plt.axhline(29.065, color="gray", ls="--", linewidth=1)
    plt.text(3.35, 29.3, "输入 29.07", ha="right", fontsize=8, color="gray")
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v - 0.5, f"{v:.2f}", ha="center",
                 color="white", fontsize=9)
    plt.ylim(28, 37.5)
    plt.ylabel("PSNR (dB)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_bar.png"), dpi=200)
    plt.close()
    print("ok fig_bar")


def fig_style():
    """去反射后 + 四种风格"""
    I = imread_cn(os.path.join(ROOT, "val_300_blended", "val_300", "blended", "val_0024.jpg"))
    Rc, _ = infer_R(I, 0.7)
    O = np.clip(I.astype(np.float32) - Rc, 0, 255).astype(np.uint8)
    imgs = [("去反射结果", O)]
    CN = {"youhua": "油画", "manhua": "漫画", "shuimo": "水墨", "saibo": "赛博朋克"}
    for name, fn in F4.FENGGES:
        try:
            imgs.append((CN.get(name, name), fn(O)))
        except Exception as e:
            print("style fail", name, e)
    h, w = O.shape[:2]
    s = 460
    cols, rows = 3, 2
    canvas = np.full((rows * (s + 26) + 6, cols * (s + 8) + 4, 3), 255, np.uint8)
    from PIL import Image, ImageDraw, ImageFont
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
    for j, (nm, im) in enumerate(imgs):
        r_, c_ = divmod(j, cols)
        p = cv2.resize(im, (s, s))
        pil.paste(Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)),
                  (c_ * (s + 8) + 2, r_ * (s + 26) + 26))
        dr.text((c_ * (s + 8) + 8, r_ * (s + 26) + 4), nm, fill="black", font=font)
    pil.save(os.path.join(FIG, "fig_style.png"))
    print("ok fig_style", [x[0] for x in imgs])


if __name__ == "__main__":
    fig_r_heat()
    fig_oracle()
    fig_bar()
    fig_style()
