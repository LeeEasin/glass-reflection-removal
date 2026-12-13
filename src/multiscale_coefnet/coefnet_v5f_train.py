# -*- coding: utf-8 -*-
"""
v5f：把锐基修正的系数网格从 1/64（16px 块，v5c）做细到 1/128（8px 块）

动机（第二十四轮 oracle，全量 300）：
  6 个高斯基的 oracle 随网格变细持续上升：1/16→1/32→1/64 为 37.33→38.87→40.06；
  在 60 张难子集上补测 1/64→1/128 仍有 +0.83（36.64→37.48）。
  说明"更细的系数网格"在表示层仍有空间，值得让网络试一次。

结构：v5b 冻结 + ThinNetF（在 1/32 特征上再上采样两级到 1/128，head 零初始化）
      → 起点严格 = v5b(32.365 全量 / 30.762 前 60)。
训练设置与 v5c 完全一致（20 epoch、LR 1.5e-4、同损失/增广），只改输出网格。
权重 coefnet_v5f_thin.pth，日志 结果/审计/coefnet_v5f.txt
"""
import os
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, tv2, TIN, VIN, VGT, OUT
from coefnet_v5_train import CoefNetV5, psnr_ab
from coefnet_v5c_train import DS6, multiscale6

EPOCHS = 20
BATCH = 6
LR = 1.5e-4
EVAL_EVERY = 4
EVAL_N = 60
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ThinNetF(nn.Module):
    """比 ThinNet 多一级上采样：1/32 → 1/64 → 1/128，head 输出 6 通道"""

    def __init__(self):
        super().__init__()
        bb = models.resnet18(weights=None)
        self.c1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)
        self.c3 = bb.layer2
        self.c4 = bb.layer3
        self.c5 = bb.layer4
        self.up = nn.Sequential(                      # 1/32 → 1/64（与 v5b/v5c 同结构，可热启动）
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
        )
        self.up2 = nn.Sequential(                     # 1/64 → 1/128（新增）
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(True),
        )
        self.head = nn.Conv2d(128, 6, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.c1(x)
        h = self.c2(h)
        h = self.c3(h)
        h = self.c4(h)
        h = self.c5(h)
        h = self.up(h)
        h = self.up2(h)
        return self.head(h)


class CoefNetV5F(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = CoefNetV5()
        self.base.corr.load_state_dict(
            torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                       map_location="cpu", weights_only=True))
        for p in self.base.parameters():
            p.requires_grad = False
        self.base.eval()
        self.thin = ThinNetF()
        sd = torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                        map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
        self.thin.load_state_dict(sd, strict=False)    # 只命中 c*/up.*，up2/head 用默认初始化

    def forward(self, x, basis6):
        B, _, H, W = basis6.shape
        with torch.no_grad():
            R_base = self.base(x, basis6[:, 2:].contiguous())
        d = self.thin(x)                                   # (B,6,H/128,W/128)
        du = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
        du = du.view(B, 3, 2, H, W)
        R_thin = (du * basis6[:, None, :2]).sum(2)
        return R_base + R_thin


def quick_eval(net, files, n=EVAL_N):
    net.thin.eval()
    p = []
    with torch.no_grad():
        for f in files[:n]:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            I32 = I.astype(np.float32)
            gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
            basis = torch.from_numpy(multiscale6(gray)[None]).float().to(DEV)
            X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            R = net(X, basis)
            O = torch.clamp(X * 255.0 - R, 0, 255)[0].permute(1, 2, 0).cpu().numpy()
            Tc = T[4:-4, 4:-4].astype(np.float64)
            p.append(psnr_ab(O[4:-4, 4:-4].astype(np.float64), Tc))
    net.thin.train()
    return float(np.mean(p))


def main():
    log = open(os.path.join(OUT, "coefnet_v5f.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("v5f：v5b（冻结）+ 锐基修正，系数网格 1/128（8px 块；v5c 为 1/64、16px）")
    P("=" * 78)

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    dl = DataLoader(DS6(tf), batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = CoefNetV5F().to(DEV)
    P(f"可训练参数 {sum(p.numel() for p in net.thin.parameters()):,}")
    p0 = quick_eval(net, vf)
    P(f"起点（=v5b）：前 {EVAL_N} 张 {p0:.3f}")

    opt = torch.optim.AdamW(net.thin.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best, best_ep = p0, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        net.thin.train()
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
            torch.nn.utils.clip_grad_norm_(net.thin.parameters(), 5.0)
            opt.step()
            tot += float(torch.abs(O - Tf).mean()) * Xin.shape[0]
            cnt += Xin.shape[0]
            pbar.set_postfix(L1=f"{tot / max(cnt, 1):.3f}")
        pbar.close()
        sched.step()
        msg = f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s"
        if (ep + 1) % EVAL_EVERY == 0:
            pv = quick_eval(net, vf)
            msg += f"  验证 {pv:.3f}"
            if pv > best:
                best, best_ep = pv, ep + 1
                torch.save(net.thin.state_dict(), os.path.join(WDIR, "coefnet_v5f_thin.pth"))
                msg += "  ←最优，已保存"
        P(msg)

    if best_ep == 0:
        torch.save(net.thin.state_dict(), os.path.join(WDIR, "coefnet_v5f_thin.pth"))
    P(f"\n最优：ep {best_ep}，前 {EVAL_N} 张 {best:.3f}（起点 {p0:.3f}）")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
