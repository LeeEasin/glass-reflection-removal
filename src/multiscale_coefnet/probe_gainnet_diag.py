# -*- coding: utf-8 -*-
"""
诊断：GainNet 学不动的根因排查

问题：MSE 损失下 g 仍卡 1.03。两个假设：
  H1 oracle 上界是"真值拟合噪声"：8×8 LS 增益多为 1 附近的噪声块，
     真实可学信号极小（→网络学不动是对的，上界虚高）
  H2 训练有 bug：head 梯度太小/结构问题（→需要修）

本脚本在 20 张训练图上：
  1. 算 oracle 8×8 增益图统计（均值/标准差/分位/直方图）+ 对应 PSNR 增益
  2. 算 oracle 增益与启发式 1/t̂^0.5 的相关性（有信号→相关高）
  3. 实测 GainNet head 的梯度范数（训练一步前后）
"""
import os
import sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gainnet_train import (GainResNet, DEV, build_gain_input, apply_gain, local_stats_torch,
                           CACHE, TGT, T_MIN)
from torch.utils.data import DataLoader
from gainnet_train import GainDS

OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"


def psnr_np(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    log = open(os.path.join(OUT, "gainnet_diag.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))[:20]
    ds = GainDS(tf, "train", TGT)
    dl = DataLoader(ds, batch_size=4, shuffle=False)

    # ---- 1. oracle 增益统计 + 与 1/t̂ 相关性 ----
    all_g, all_h = [], []
    g_psnr, v_psnr = [], []
    scale_psnr = {}   # 不同块尺度的 oracle PSNR
    for I, O, R, T in dl:
        O = O.to(DEV)
        R = R.to(DEV)
        T = T.to(DEV)
        with torch.no_grad():
            gray = O.mean(dim=1, keepdim=True)
            mu, sd = local_stats_torch(gray)
            q = torch.clamp(torch.quantile(sd.flatten(1), 0.70, dim=1), min=1.0)
            t_hat = torch.clamp(sd / q[:, None, None, None], T_MIN, 1.0)
            D = O - mu
            G = T - mu
            B, C, H, W = O.shape
            # 8×8 LS 增益（分通道求和）
            Db = F_fold(D.view(B, C, 8, H // 8, 8, W // 8))
            Gb = F_fold(G.view(B, C, 8, H // 8, 8, W // 8))
            num = (Db * Gb).sum(dim=1)
            den = (Db * Db).sum(dim=1)
            gmap = num / torch.clamp(den, min=1e-6)
            gmap = torch.clamp(gmap, 1.0, 2.5)     # 与 g8_lo1 一致
            gfull = torch.nn.functional.interpolate(gmap[:, None], size=(H, W), mode="bilinear",
                                                    align_corners=False)
            O2 = mu + D * gfull
            heur = 1.0 / torch.clamp(t_hat, T_MIN, 1.0) ** 0.5   # 固定λ=0.5 的启发式增益
            # 启发式增益也折到 8×8 块均值，与 oracle 同尺度
            hb = F_fold(heur.view(B, 1, 8, H // 8, 8, W // 8)) / (H * W // 64)
            for b in range(B):
                v_psnr.append(psnr_np(O[b].cpu().numpy(), T[b].cpu().numpy()))
                g_psnr.append(psnr_np(O2[b].cpu().numpy(), T[b].cpu().numpy()))
                gm = gmap[b].flatten().cpu().numpy()
                hm = hb[b].flatten().cpu().numpy()
                all_g.append(gm)
                all_h.append(hm)

            # ---- 尺度测试：块 = 512/256/128/64 像素（grid 1/2/4/8）----
            for grid in (1, 2, 4, 8):
                gs = H // grid if H // grid >= 1 else 1
                Db2 = F_fold(D.view(B, C, gs, H // gs, gs, W // gs)) if gs > 1 else D.sum(dim=(2, 3), keepdim=True).view(B, C, 1, 1)
                Gb2 = F_fold(G.view(B, C, gs, H // gs, gs, W // gs)) if gs > 1 else G.sum(dim=(2, 3), keepdim=True).view(B, C, 1, 1)
                g2 = ((Db2 * Gb2).sum(dim=1) / torch.clamp((Db2 * Db2).sum(dim=1), min=1e-6))
                g2 = torch.clamp(g2, 1.0, 2.5)
                g2f = torch.nn.functional.interpolate(g2[:, None], size=(H, W), mode="bilinear",
                                                      align_corners=False)
                O3 = mu + D * g2f
                key = f"块{512 // grid}px"
                for b in range(B):
                    scale_psnr.setdefault(key, []).append(
                        psnr_np(O3[b].cpu().numpy(), T[b].cpu().numpy()))
    all_g = np.concatenate(all_g)
    all_h = np.concatenate(all_h)
    corr = float(np.corrcoef(all_g, all_h)[0, 1])
    P(f"oracle 8×8 增益（g∈[1,2.5]，20 张训练图，{len(all_g)} 块）")
    P(f"  均值 {all_g.mean():.3f}  标准差 {all_g.std():.3f}  "
      f"分位 25/50/75/90: {np.percentile(all_g,25):.2f}/{np.percentile(all_g,50):.2f}/"
      f"{np.percentile(all_g,75):.2f}/{np.percentile(all_g,90):.2f}")
    P(f"  直方图（1.0~1.2 / 1.2~1.5 / 1.5~2.0 / 2.0~2.5）："
      f"{(all_g<1.2).mean():.1%} / {((all_g>=1.2)&(all_g<1.5)).mean():.1%} / "
      f"{((all_g>=1.5)&(all_g<2.0)).mean():.1%} / {(all_g>=2.0).mean():.1%}")
    P(f"  与启发式 1/t̂^0.5 的相关系数：{corr:.3f}")
    P(f"  启发式增益均值（全像素）：{all_h.mean():.3f}")
    P(f"  PSNR：v3 {np.mean(v_psnr):.3f} → oracle {np.mean(g_psnr):.3f}（{np.mean(g_psnr)-np.mean(v_psnr):+.3f}）")
    P(f"\n尺度测试（同样的 20 张训练裁剪，oracle 增益 g∈[1,2.5]）：")
    P(f"  {'块尺度':12s} {'PSNR':>9s} {'相对v3':>9s}")
    for key, vals in scale_psnr.items():
        P(f"  {key:12s} {np.mean(vals):9.3f} {np.mean(vals) - np.mean(v_psnr):+9.3f}")

    # ---- 2. head 梯度实测 ----
    net = GainResNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    I, O, R, T = next(iter(dl))
    I, O, R, T = I.to(DEV), O.to(DEV), R.to(DEV), T.to(DEV)
    x, mu = build_gain_input(O, R)
    a = net(x)
    O2, g = apply_gain(a, O, mu)
    w = 1.0 + 3.0 * torch.clamp((I - T).abs().mean(dim=1, keepdim=True) / 20.0, 0, 1)
    mse = ((O2 - T) ** 2 * w).mean() / 100.0
    mse.backward()
    gw = net.head.weight.grad
    gb = net.head.bias.grad
    P(f"\nhead 梯度实测（随机初始化状态）：")
    P(f"  head.weight.grad 范数 {float(gw.norm()):.3e}（权重形状 {tuple(gw.shape)}）")
    P(f"  head.bias.grad      {float(gb.abs().max()):.3e}  值 {gb.flatten().tolist()}")
    P(f"  损失值 {float(mse):.4f}  g均值 {float(g.mean()):.3f}")
    log.close()


def F_fold(x):
    """(B,C,8,h,8,w) → (B,C,8,8)：块内求和"""
    B, C, g1, h, g2, w = x.shape
    return x.permute(0, 1, 2, 4, 3, 5).reshape(B, C, g1, g2, h * w).sum(dim=-1)


if __name__ == "__main__":
    main()
