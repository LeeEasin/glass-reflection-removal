# -*- coding: utf-8 -*-
"""
v5c：在 v5b 之上再加"锐利基"修正（σ=2、4），专门对付反射纹理残留

依据（探针 97/98）：
  用户圈出的强反射区域，4 基(8~64) 的局部上界只有 25.71（v5b 已 23.94）；
  加 σ=2、4 后局部上界 26.88、全量前 60 张 33.54→34.62（+1.08）。
  说明残差主要是"比 σ=8 更锐利"的结构，值得单独学。

结构（严格增量，不退化）：
  R = R_v5b（冻结） + Σ_{c,k∈{σ2,σ4}} δ'_{c,k} · G_k
  δ' 初始 0 → 起点严格等于 v5b（32.365），训练只会更好。
  ThinNet 骨干从 v5b 的修正网络热启动，head 零初始化。

输出 结果/审计/coefnet_v5c.txt，权重 coefnet_v5c_thin.pth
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
from torchvision import models
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, tv2, TIN, TGT, VIN, VGT, OUT
from coefnet_v5_train import CoefNetV5, CorrNet, psnr_ab

CROP = 512
SIGMAS6 = (2, 4, 8, 16, 32, 64)      # 前两个是新增的锐基
EPOCHS = 20
BATCH = 6
LR = 1.5e-4
CROP_EVAL = 4
EVAL_EVERY = 4
EVAL_N = 60
WDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def multiscale6(gray):
    return np.stack([cv2.GaussianBlur(gray, (0, 0), s) for s in SIGMAS6], axis=0)


class DS6(Dataset):
    """与 CoefDS 同款裁剪/翻转/抖动，但基扩到 6 个"""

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
        I = I[y:y + CROP, x:x + CROP]
        T = T[y:y + CROP, x:x + CROP]
        if np.random.rand() < 0.5:
            I, T = I[:, ::-1], T[:, ::-1]
        If = I.astype(np.float32)
        Tf = T.astype(np.float32)
        if np.random.rand() < 0.3:
            a = 1.0 + (np.random.rand() - 0.5) * 0.1
            b = (np.random.rand() - 0.5) * 8.0
            If = np.clip(If * a + b, 0, 255)
            Tf = np.clip(Tf * a + b, 0, 255)
        gray = cv2.cvtColor(np.clip(If, 0, 255).astype(np.uint8),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)
        basis = multiscale6(gray)
        return (torch.from_numpy(np.ascontiguousarray(If.transpose(2, 0, 1) / 255.0)),
                torch.from_numpy(basis),
                torch.from_numpy(np.ascontiguousarray(If.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(Tf.transpose(2, 0, 1))))


class ThinNet(nn.Module):
    """锐基修正网络：结构同 CorrNet，head 输出 3×2=6 通道"""

    def __init__(self):
        super().__init__()
        bb = models.resnet18(weights=None)
        self.c1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)
        self.c3 = bb.layer2
        self.c4 = bb.layer3
        self.c5 = bb.layer4
        self.up = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
        )
        self.head = nn.Conv2d(256, 6, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.c1(x)
        h = self.c2(h)
        h = self.c3(h)
        h = self.c4(h)
        h = self.c5(h)
        h = self.up(h)
        return self.head(h)


class CoefNetV5C(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = CoefNetV5()
        self.base.corr.load_state_dict(
            torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                       map_location="cpu", weights_only=True))
        for p in self.base.parameters():
            p.requires_grad = False
        self.base.eval()
        self.thin = ThinNet()
        # 骨干从 v5b 的修正网络热启动
        sd = torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                        map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
        self.thin.load_state_dict(sd, strict=False)

    def forward(self, x, basis6):
        B, _, H, W = basis6.shape
        with torch.no_grad():
            R_base = self.base(x, basis6[:, 2:].contiguous())     # 4 基（σ=8..64）
        d = self.thin(x)                                          # (B,6,g,g)
        du = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
        du = du.view(B, 3, 2, H, W)                               # σ=2,4 两组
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
            h, w = I.shape[:2]
            I32 = I.astype(np.float32)
            gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
            basis = torch.from_numpy(multiscale6(gray)[None]).float().to(DEV)
            X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            R = net(X, basis)
            O = torch.clamp(X * 255.0 - R, 0, 255)[0].permute(1, 2, 0).cpu().numpy()
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            p.append(psnr_ab(O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc))
    net.thin.train()
    return float(np.mean(p))


def main():
    log = open(os.path.join(OUT, "coefnet_v5c.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("v5c：v5b（冻结）+ 锐基(sigma=2,4)修正")
    P("=" * 78)

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    dl = DataLoader(DS6(tf), batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = CoefNetV5C().to(DEV)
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
                torch.save(net.thin.state_dict(), os.path.join(WDIR, "coefnet_v5c_thin.pth"))
                msg += "  ←最优，已保存"
        P(msg)

    if best_ep == 0:
        torch.save(net.thin.state_dict(), os.path.join(WDIR, "coefnet_v5c_thin.pth"))
    P(f"\n最优：ep {best_ep}，前 {EVAL_N} 张 {best:.3f}（起点 {p0:.3f}）")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
