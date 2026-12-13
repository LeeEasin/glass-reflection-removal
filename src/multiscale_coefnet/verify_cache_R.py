# -*- coding: utf-8 -*-
"""
核验：缓存 val_R / train_R 是否就是当前 v3 模型输出的反射层？

背景：探针 93 用缓存 R 重算 I−R̂ 只得 30.786 dB，而缓存 val_out（模型直接输出）
是 31.485 dB —— 差 0.7 dB。若缓存 R 是旧模型或旧口径写的，那么所有
"用缓存 R 做特征/统计"的结论都要重新审视。

本脚本抽 8 张 val，用当前权重重算 R，与缓存 R 对比。
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import CoefResNet, DEV, multiscale_basis, build_reflection

CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
W = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights\coefnet_v3.pth"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    net = CoefResNet().to(DEV)
    net.load_state_dict(torch.load(W, map_location=DEV, weights_only=True))
    net.eval()

    log = open(os.path.join(OUT, "verify_cache_R.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 70)
    P("核验缓存 R 与当前模型输出是否一致（val 抽 8 张）")
    P("=" * 70)

    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))[::37][:8]
    P("  文件            缓存R均值  新算R均值  平均绝对差  最大差  相关系数  缓存O重算Δ")
    for f in vf:
        I = imread_cn(os.path.join(vin, f))
        I32 = I.astype(np.float32)
        Rc = cv2.imdecode(np.fromfile(os.path.join(CACHE, "val_R", f), dtype=np.uint8), -1)
        if Rc is None:
            P(f"  {f:15s} 缓存 R 读取失败")
            continue
        Rc = Rc.astype(np.float32) / 5.0
        gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
        basis = multiscale_basis(gray)
        X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
        Bs = torch.from_numpy(basis[None]).float().to(DEV)
        with torch.no_grad():
            Rn = build_reflection(net(X), Bs, (I.shape[0], I.shape[1]))[0, 0].cpu().numpy()

        O_cache = imread_cn(os.path.join(CACHE, "val_out", f)).astype(np.float32)
        O_new = np.clip(I32 - Rn[:, :, None], 0, 255)
        d_o = float(np.abs(O_cache - O_new).mean())
        corr = float(np.corrcoef(Rc.reshape(-1), Rn.reshape(-1))[0, 1])
        P(f"  {f:15s} {Rc.mean():8.2f} {Rn.mean():9.2f} {np.abs(Rc - Rn).mean():10.2f} "
          f"{np.abs(Rc - Rn).max():7.1f}  {corr:8.3f}  {d_o:9.2f}")

    P("\n（'缓存O重算Δ' = 缓存 val_out 与新算 I−R 的平均绝对差；接近 0 说明 val_out 是当前模型产出）")
    log.close()


if __name__ == "__main__":
    main()
