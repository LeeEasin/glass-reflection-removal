# -*- coding: utf-8 -*-
"""
U-Net v2：全量 + 偏置采样，认真训一次

快验（1500 张 / 6 epoch）发现 U-Net 基本输出 R≈0（难 30 张 20.6，等于不动），
原因仍是数据里 70% 裁剪无反射，网络学"不动"。

本版改动：
  - 全量 5000 张，30 epoch
  - 50% 概率取"反射最强"的 256 窗口
  - 每 5 epoch 验证难/易 30 张，保存最优
判断标准：难 30 张要明显超过 v5b 的 27.8，否则放弃这条路线。
输出 结果/审计/unet_v2.txt，权重 coefnet_unet_v2.pth
"""
import os
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, TIN, TGT, VIN, VGT, OUT
from unet_train import UNet, psnr_ab

CROP = 256
EPOCHS = 30
BATCH = 8
LR = 2e-4
CROP_EVAL = 4
EVAL_EVERY = 5
P_FOCUS = 0.5
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DSPairFocus(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        f = self.names[i]
        for _ in range(4):
            I = imread_cn(os.path.join(TIN, f))
            T = imread_cn(os.path.join(TGT, f))
            if I is not None and T is not None and I.shape == T.shape:
                break
            f = self.names[(i + 1) % len(self.names)]
        h, w = I.shape[:2]
        if h < CROP or w < CROP:
            I = cv2.resize(I, (CROP, CROP))
            T = cv2.resize(T, (CROP, CROP))
            h = w = CROP
        Ic = I.astype(np.float32)
        Tc = T.astype(np.float32)
        if np.random.rand() < P_FOCUS:
            Dm = np.abs(Ic - Tc).mean(2)
            dz = cv2.resize(Dm, (8, 8), interpolation=cv2.INTER_AREA)
            gy, gx = np.unravel_index(np.argmax(dz), dz.shape)
            y = int(np.clip(gy * h / 8 - CROP / 2, 0, h - CROP))
            x = int(np.clip(gx * w / 8 - CROP / 2, 0, w - CROP))
        else:
            y = np.random.randint(0, h - CROP + 1)
            x = np.random.randint(0, w - CROP + 1)
        Ic = Ic[y:y + CROP, x:x + CROP]
        Tc = Tc[y:y + CROP, x:x + CROP]
        if np.random.rand() < 0.5:
            Ic, Tc = Ic[:, ::-1], Tc[:, ::-1]
        if np.random.rand() < 0.5:
            a = np.random.uniform(0.6, 1.4)
            Ic = np.clip(Tc + a * (Ic - Tc), 0, 255)
        return (torch.from_numpy(np.ascontiguousarray(Ic.transpose(2, 0, 1) / 255.0)),
                torch.from_numpy(np.ascontiguousarray(Ic.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(Tc.transpose(2, 0, 1))))


def eval_files(net, files):
    net.eval()
    p = []
    with torch.no_grad():
        for f in files:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            I32 = I.astype(np.float32)
            X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            R = net(X)
            O = torch.clamp(X * 255.0 - R, 0, 255)[0].permute(1, 2, 0).cpu().numpy()
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            p.append(psnr_ab(O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc))
    net.train()
    return float(np.mean(p))


def main():
    log = open(os.path.join(OUT, "unet_v2.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 72)
    P(f"U-Net v2：全量数据 + 偏置采样 {P_FOCUS:.0%}，{EPOCHS} epoch")
    P("=" * 72)

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    dl = DataLoader(DSPairFocus(tf), batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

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
    hard = [f for _, f in tmp[:30]]
    easy = [f for _, f in tmp[-30:]]
    P(f"监控：难 30（{tmp[0][0]:.1f}~{tmp[29][0]:.1f}）/ 易 30")

    net = UNet().to(DEV)
    P(f"参数量 {sum(p.numel() for p in net.parameters()):,}")
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best, best_ep = -9e9, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{EPOCHS}", ncols=92, leave=False, unit="batch")
        for X, If, Tf in pbar:
            X = X.to(DEV, non_blocking=True)
            If = If.to(DEV, non_blocking=True)
            Tf = Tf.to(DEV, non_blocking=True)
            R = net(X)
            O = torch.clamp(If - R, 0, 255)
            w = 1.0 + 8.0 * torch.clamp((If - Tf).abs().mean(1, keepdim=True) / 15.0, 0, 1)
            loss = (torch.abs(O - Tf) * w).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(torch.abs(O - Tf).mean()) * X.shape[0]
            cnt += X.shape[0]
            pbar.set_postfix(L1=f"{tot / max(cnt, 1):.3f}")
        pbar.close()
        sched.step()
        msg = (f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  "
               f"用时 {time.time() - t0:.0f}s")
        if (ep + 1) % EVAL_EVERY == 0:
            ph = eval_files(net, hard)
            pe = eval_files(net, easy)
            msg += f"  难30 {ph:.3f}  易30 {pe:.3f}"
            if ph > best:
                best, best_ep = ph, ep + 1
                torch.save(net.state_dict(), os.path.join(WDIR, "coefnet_unet_v2.pth"))
                msg += "  ←最优"
        P(msg)

    P(f"\n最优 ep {best_ep}：难 30 张 {best:.3f}（v5b 对照 27.8）")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
