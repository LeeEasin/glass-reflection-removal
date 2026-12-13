# -*- coding: utf-8 -*-
"""
U-Net 逐像素反射估计（可行性验证版）

目的：验证"彻底解决"的唯一路径——逐像素估计反射层。
  前面已证明：平滑基的局部上限只有 26.9 dB，纹理在原则上表达不了；
  而网络其实会定位（相关 0.73），只是输出是平滑色块。

结构：轻量 U-Net（base=32），输入 I，输出全分辨率 3 通道 R̂，O = I − R̂。
训练：256 裁剪、1500 张（快验）、6 epoch；监控强反射 30 张。
说明：这是"深度为主"的对照方案，主方案仍是 v5b（传统基 + 网络估参数）。
输出 结果/审计/unet.txt，权重 coefnet_unet.pth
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

CROP = 256
N_TRAIN = 1500
EPOCHS = 6
BATCH = 8
LR = 2e-4
CROP_EVAL = 4
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr_ab(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


class DSPair(Dataset):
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
        y = np.random.randint(0, h - CROP + 1)
        x = np.random.randint(0, w - CROP + 1)
        Ic = I[y:y + CROP, x:x + CROP].astype(np.float32)
        Tc = T[y:y + CROP, x:x + CROP].astype(np.float32)
        if np.random.rand() < 0.5:
            Ic, Tc = Ic[:, ::-1], Tc[:, ::-1]
        if np.random.rand() < 0.5:
            a = np.random.uniform(0.6, 1.4)
            Ic = np.clip(Tc + a * (Ic - Tc), 0, 255)
        return (torch.from_numpy(np.ascontiguousarray(Ic.transpose(2, 0, 1) / 255.0)),
                torch.from_numpy(np.ascontiguousarray(Ic.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(Tc.transpose(2, 0, 1))))


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.e1 = nn.Sequential(cbr(3, base), cbr(base, base))
        self.e2 = nn.Sequential(nn.MaxPool2d(2), cbr(base, base * 2), cbr(base * 2, base * 2))
        self.e3 = nn.Sequential(nn.MaxPool2d(2), cbr(base * 2, base * 4), cbr(base * 4, base * 4))
        self.e4 = nn.Sequential(nn.MaxPool2d(2), cbr(base * 4, base * 8), cbr(base * 8, base * 8))
        self.d3 = nn.Sequential(cbr(base * 8 + base * 4, base * 4), cbr(base * 4, base * 4))
        self.d2 = nn.Sequential(cbr(base * 4 + base * 2, base * 2), cbr(base * 2, base * 2))
        self.d1 = nn.Sequential(cbr(base * 2 + base, base), cbr(base, base))
        self.out = nn.Conv2d(base, 3, 1)

    def forward(self, x):
        h1 = self.e1(x)
        h2 = self.e2(h1)
        h3 = self.e3(h2)
        h4 = self.e4(h3)
        u3 = F.interpolate(h4, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.d3(torch.cat([u3, h3], 1))
        u2 = F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat([u2, h2], 1))
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.d1(torch.cat([u1, h1], 1))
        return self.out(u1)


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
    log = open(os.path.join(OUT, "unet.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 70)
    P(f"U-Net 逐像素反射估计（快验：{N_TRAIN} 张，{EPOCHS} epoch，{CROP} 裁剪）")
    P("=" * 70)

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng = np.random.RandomState(0)
    tf = [tf[i] for i in rng.choice(len(tf), min(N_TRAIN, len(tf)), replace=False)]
    dl = DataLoader(DSPair(tf), batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    # 监控集：输入最差 30 张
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
    P(f"监控集：难 30（输入 {tmp[0][0]:.1f}~{tmp[29][0]:.1f}）/ 易 30")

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
        ph = eval_files(net, hard)
        pe = eval_files(net, easy)
        msg = (f"  epoch {ep + 1}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  "
               f"难30 {ph:.3f}  易30 {pe:.3f}  用时 {time.time() - t0:.0f}s")
        if ph > best:
            best, best_ep = ph, ep + 1
            torch.save(net.state_dict(), os.path.join(WDIR, "coefnet_unet.pth"))
            msg += "  ←最优"
        P(msg)

    P(f"\n最优 ep {best_ep}：难 30 张 {best:.3f}")
    P(f"对照：v3 27.81 / v5b 27.81（同 30 张）")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
