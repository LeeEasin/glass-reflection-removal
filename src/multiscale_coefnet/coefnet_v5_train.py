# -*- coding: utf-8 -*-
"""
乙方案 v5：给 v3 加"彩色 + 更细"的反射修正层（残差式微调）

动机（探针 94/95）：
  v3 的反射层是"灰阶 + 4 个高斯基 + 1/64 系数网格"，强反射图只减掉约 36%；
  反射是彩色的（val_0024 强反射区需要 B 1.44× / G 0.82× / R 0.56×），
  而用统计特征预测修正量行不通（块级相关 0.087，仅 +0.12 dB；
  但 oracle 两级有 +1.67 dB）→ 修正量依赖反射内容，必须让网络学。

v5 结构（"v3 + 修正"）：
  R = Σ_k ( α_k + δ_{c,k} ) · G_k
    α_k     = v3 的 4 通道灰阶系数（**冻结**，1/64 网格）
    δ_{c,k} = 新网络的 12 通道彩色修正系数（1/16 网格，初始为 0）
  初始 δ=0 时输出严格等于 v3，训练只会让它变好，不会退化。

其余不变：重建仍是传统多尺度高斯基；损失对强反射区加权 1+8×，TV 0.005。
结果写入 结果/审计/coefnet_v5.txt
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
from coefnet_v3_train import (CoefDS, CoefResNet, SIGMAS,
                              imread_cn, multiscale_basis, tv2,
                              TIN, TGT, VIN, VGT, OUT)

WDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
W_V3 = os.path.join(WDIR, "coefnet_v3.pth")
EPOCHS = 12
BATCH = 6
LR = 2e-4
CROP_EVAL = 4
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr_ab(a, b):
    """两幅图直接算 PSNR（coefnet_v3_train 里的 psnr 是 (sse,n) 签名，别混用）"""
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


class CorrNet(nn.Module):
    """修正网络：ResNet18 骨干（1/32）→ 上采样到 1/16 → 12 通道修正系数"""

    def __init__(self, nscale=len(SIGMAS)):
        super().__init__()
        bb = models.resnet18(weights=None)
        self.c1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)
        self.c3 = bb.layer2
        self.c4 = bb.layer3
        self.c5 = bb.layer4                          # 1/32
        self.up = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
        )                                            # 1/16
        self.head = nn.Conv2d(256, 3 * nscale, 1)
        nn.init.zeros_(self.head.weight)             # 起点 = 不做任何修正
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.c1(x)
        h = self.c2(h)
        h = self.c3(h)
        h = self.c4(h)
        h = self.c5(h)
        h = self.up(h)
        return self.head(h)


class CoefNetV5(nn.Module):
    """v3（冻结）+ 彩色修正"""

    def __init__(self):
        super().__init__()
        self.base = CoefResNet()
        self.base.load_state_dict(torch.load(W_V3, map_location="cpu", weights_only=True))
        for p in self.base.parameters():
            p.requires_grad = False
        self.base.eval()
        self.corr = CorrNet()
        # 修正网络的骨干也用 v3 的初始化（更好的起点）
        sd = torch.load(W_V3, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items()
              if not k.startswith("head.") and not k.startswith("extra.")}
        self.corr.load_state_dict(sd, strict=False)

    def forward(self, x, basis):
        with torch.no_grad():
            a = self.base(x)                         # (B,4,g,g) 灰阶系数
        d = self.corr(x)                             # (B,12,g,g) 彩色修正
        H, W = basis.shape[-2:]
        au = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
        du = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
        du = du.view(du.shape[0], 3, len(SIGMAS), H, W)
        coef = au[:, None] + du                      # (B,3,4,H,W)
        R = (coef * basis[:, None]).sum(2)           # (B,3,H,W)
        return R


def main():
    log = open(os.path.join(OUT, "coefnet_v5.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("乙方案 v5：v3（冻结）+ 彩色修正系数（1/16 网格，初始 0）")
    P("=" * 84)
    P(f"修正 {3 * len(SIGMAS)} 通道，加权 1+8×，TV 0.005，{EPOCHS} epoch，LR {LR}")

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    ds = CoefDS(tf, TIN, TGT)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = CoefNetV5().to(DEV)
    base_params = sum(p.numel() for p in net.base.parameters())
    corr_params = sum(p.numel() for p in net.corr.parameters())
    P(f"参数量：冻结的 v3 {base_params:,} + 可训练修正 {corr_params:,}")

    opt = torch.optim.AdamW(net.corr.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.corr.train()
        tot, cnt = 0.0, 0
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{EPOCHS}", ncols=96, leave=False, unit="batch")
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
        P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  "
          f"用时 {time.time() - t0:.0f}s")
        if (ep + 1) % 2 == 0:
            torch.save(net.corr.state_dict(), os.path.join(WDIR, f"coefnet_v5_corr_ep{ep + 1}.pth"))

    torch.save(net.corr.state_dict(), os.path.join(WDIR, "coefnet_v5_corr.pth"))
    P(f"\n修正网络权重已保存 → {os.path.join(WDIR, 'coefnet_v5_corr.pth')}")

    # ---------------- 验证（v3 / v5 同口径） ----------------
    net.corr.eval()
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l, v5_l = [], [], []
    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis_np = multiscale_basis(gray)
            X = torch.from_numpy(If.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis_np[None]).float().to(DEV)

            R4 = net(X, Bs)
            O4 = torch.clamp(X * 255.0 - R4, 0, 255)
            a = net.base(X)
            au = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
            R3 = (au * Bs).sum(1, keepdim=True)
            O3 = torch.clamp(X * 255.0 - R3, 0, 255)

            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            O3c = O3[0].permute(1, 2, 0).cpu().numpy()[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL]
            O4c = O4[0].permute(1, 2, 0).cpu().numpy()[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL]
            base_l.append(psnr_ab(Ic, Tc))
            v3_l.append(psnr_ab(O3c.astype(np.float64), Tc))
            v5_l.append(psnr_ab(O4c.astype(np.float64), Tc))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    v3 = np.array(v3_l)
    v5 = np.array(v5_l)
    strong = base < 24
    d = v5 - v3

    P(f"\n{'=' * 70}")
    P("val_300 结果（原分辨率、四周裁 4、全通道 PSNR）")
    P("=" * 70)
    P(f"输入基线       : {base.mean():7.3f}")
    P(f"v3（灰阶 1/64）: {v3.mean():7.3f}  ({v3.mean() - base.mean():+.3f})  "
      f"强档 {v3[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5（+彩色修正）: {v5.mean():7.3f}  ({v5.mean() - base.mean():+.3f})  "
      f"强档 {v5[strong].mean() - base[strong].mean():+.3f}")
    P(f"v5 相对 v3     : {d.mean():+.3f}   涨 {int((d > 0.1).sum())} / "
      f"平 {int((np.abs(d) <= 0.1).sum())} / 降 {int((d < -0.1).sum())}")
    P(f"\n总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
