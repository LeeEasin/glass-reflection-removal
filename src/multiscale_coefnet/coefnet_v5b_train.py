# -*- coding: utf-8 -*-
"""
v5b：接着 v5 继续训练（探针 96 证明瓶颈是训练不够，不是架构）

依据：
  同族基 1/16 网格的 oracle 上界 = 36.246 dB，而 v5 实测 32.239，
  差 4 dB —— 架构还有大量空间，12 epoch 明显欠拟合（L1 仍在 4.7 震荡）。

做法：
  从 coefnet_v5_corr_ep10.pth（训练中 L1 最低的一版）继续，
  再训 20 epoch，LR 1.5e-4 cosine；
  每 4 epoch 在 60 张 val 上快速评估 v3/v5，保存最优权重。
输出 结果/审计/coefnet_v5b.txt，权重 coefnet_v5b_corr.pth
"""
import os
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import (CoefDS, CoefResNet, SIGMAS,
                              imread_cn, multiscale_basis, tv2,
                              TIN, TGT, VIN, VGT, OUT)
from coefnet_v5_train import CorrNet, CoefNetV5, psnr_ab

WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
W_V3 = os.path.join(WDIR, "coefnet_v3.pth")
W_START = os.path.join(WDIR, "coefnet_v5_corr_ep10.pth")
EPOCHS = 20
BATCH = 6
LR = 1.5e-4
CROP_EVAL = 4
EVAL_EVERY = 4
EVAL_N = 60
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def quick_eval(net, net3, files, n=EVAL_N):
    """在 val 前 n 张上算 v3 / v5 的平均 PSNR"""
    net.corr.eval()
    p3, p5 = [], []
    with torch.no_grad():
        for f in files[:n]:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            I32 = I.astype(np.float32)
            gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
            basis = multiscale_basis(gray)
            X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            a = net3(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            R3 = (au * Bs).sum(1, keepdim=True)
            R5 = net(X, Bs)
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            O3 = torch.clamp(X * 255.0 - R3, 0, 255)[0].permute(1, 2, 0).cpu().numpy()
            O5 = torch.clamp(X * 255.0 - R5, 0, 255)[0].permute(1, 2, 0).cpu().numpy()
            p3.append(psnr_ab(O3[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc))
            p5.append(psnr_ab(O5[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc))
    net.corr.train()
    return float(np.mean(p3)), float(np.mean(p5))


def main():
    log = open(os.path.join(OUT, "coefnet_v5b.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P("v5b：从 v5 ep10 继续训练（目标逼近同网格 oracle 36.246）")
    P("=" * 80)

    net = CoefNetV5().to(DEV)
    net.corr.load_state_dict(torch.load(W_START, map_location=DEV, weights_only=True))
    net3 = CoefResNet().to(DEV)
    net3.load_state_dict(torch.load(W_V3, map_location=DEV, weights_only=True))
    net3.eval()

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    ds = CoefDS(tf, TIN, TGT)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    p3_0, p5_0 = quick_eval(net, net3, vf)
    P(f"起点（ep10）：v3 {p3_0:.3f} / v5 {p5_0:.3f}（前 {EVAL_N} 张）")

    opt = torch.optim.AdamW(net.corr.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_p5, best_ep = p5_0, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        net.corr.train()
        tot, cnt = 0.0, 0
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{EPOCHS}", ncols=92, leave=False, unit="batch")
        for Xin, Bs, If, Tf in pbar:
            Xin = Xin.to(DEV, non_blocking=True)
            Bs = Bs.to(DEV, non_blocking=True)
            If = If.to(DEV, non_blocking=True)
            Tf = Tf.to(DEV, non_blocking=True)
            R = net(Xin, Bs)
            O = torch.clamp(If - R, 0, 255)
            w = 1.0 + 8.0 * torch.clamp((If - Tf).abs().mean(1, keepdim=True) / 15.0, 0, 1)
            loss = (torch.abs(O - Tf) * w).mean() + 0.005 * tv2(R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.corr.parameters(), 5.0)
            opt.step()
            tot += float(torch.abs(O - Tf).mean()) * Xin.shape[0]
            cnt += Xin.shape[0]
            pbar.set_postfix(L1=f"{tot / max(cnt, 1):.3f}")
        pbar.close()
        sched.step()

        msg = f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s"
        if (ep + 1) % EVAL_EVERY == 0:
            _, p5 = quick_eval(net, net3, vf)
            msg += f"  验证 v5 {p5:.3f}"
            if p5 > best_p5:
                best_p5, best_ep = p5, ep + 1
                torch.save(net.corr.state_dict(), os.path.join(WDIR, "coefnet_v5b_corr.pth"))
                msg += "  ←最优，已保存"
        P(msg)

    if best_ep == 0:
        # 一次都没超过起点，也把当前权重存下来备查
        torch.save(net.corr.state_dict(), os.path.join(WDIR, "coefnet_v5b_corr.pth"))
    P(f"\n最优：ep {best_ep}，前 {EVAL_N} 张验证 v5 = {best_p5:.3f}（起点 {p5_0:.3f}）")
    P(f"权重 → {os.path.join(WDIR, 'coefnet_v5b_corr.pth')}")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
