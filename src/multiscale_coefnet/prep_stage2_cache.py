# -*- coding: utf-8 -*-
"""
A 方案预处理：用 v3 把训练集/验证集全部跑一遍，缓存输出 O1 与反射层 R1

为什么先缓存：
  第二级网络需要输入 (I, O1)。如果训练时每批都现算 v3，训练时间会翻倍。
  预先算好存盘，训练时直接读，能省一半时间。

输出：
  结果/缓存/v3_out/train_input/   （原图 jpg q95）
  结果/缓存/v3_out/train_out/     （v3 输出）
  结果/缓存/v3_out/train_R/       （R̂，存 8 位缩放，x5）
  验证集同结构 val_*

注意：R̂ 用 uint8 存（值×5，截断到 255），重建时除以 5。
"""
import os
import sys
import time
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefResNet, DEV, imread_cn, multiscale_basis,
                              build_reflection)

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"


def imwrite_cn(p, img, q=95):
    ext = os.path.splitext(p)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        buf.tofile(p)


def process(net, inp_dir, gt_dir, tag, log):
    os.makedirs(os.path.join(CACHE, f"{tag}_input"), exist_ok=True)
    os.makedirs(os.path.join(CACHE, f"{tag}_out"), exist_ok=True)
    os.makedirs(os.path.join(CACHE, f"{tag}_R"), exist_ok=True)

    files = sorted(f for f in os.listdir(inp_dir) if f.lower().endswith((".jpg", ".png")))
    t0 = time.time()
    done = 0
    for i, f in enumerate(files):
        I = imread_cn(os.path.join(inp_dir, f))
        if I is None:
            continue
        If = I.astype(np.float32)
        gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            R = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()
        O = np.clip(If - R[:, :, None], 0, 255).astype(np.uint8)

        imwrite_cn(os.path.join(CACHE, f"{tag}_input", f), I)
        imwrite_cn(os.path.join(CACHE, f"{tag}_out", f), O)
        # R̂ 存 8 位（×5）
        Rs = np.clip(R * 5, 0, 255).astype(np.uint8)
        imwrite_cn(os.path.join(CACHE, f"{tag}_R", f), Rs)

        done += 1
        if (i + 1) % 200 == 0:
            s = f"  [{tag}] {i + 1}/{len(files)}  用时 {time.time() - t0:.0f}s"
            print(s, flush=True)
            log.write(s + "\n")
            log.flush()
    return done


def main():
    os.makedirs(CACHE, exist_ok=True)
    log = open(os.path.join(CACHE, "preprocess_log.txt"), "w", encoding="utf-8")
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    n1 = process(net, TIN, TGT, "train", log)
    n2 = process(net, VIN, VGT, "val", log)
    s = f"完成：训练 {n1} 张，验证 {n2} 张，缓存目录 {CACHE}"
    print(s)
    log.write(s + "\n")
    log.close()


if __name__ == "__main__":
    main()