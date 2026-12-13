# -*- coding: utf-8 -*-
"""
乙方案 v3：强骨干 + 传统多尺度基，网络从"纯传统解"开始只学修正

与 v2 的区别：
  1. 骨干从自建 6 层 CNN 换成 **ImageNet 预训练的 ResNet18**（与 RefNet 同源，
     参数量 12.5M，与 RefNet 的 12.7M 基本一致）
  2. **网络初始状态 = 纯传统方案**：head 权重置零、偏置初始化为传统统计系数
     [σ8, σ16, σ32, σ64] = [0.0253, 0.0327, 0.0173, 0.0128]
     即训练开始时 O = I − ΣαₖGₖ 就已经是"传统固定系数"的输出，
     网络学到的是在这个基础上的**空间自适应修正**
  3. 输出仍是 4 通道系数网格（不是逐像素图），传统仍负责全部图像重建

这样"传统为主"体现在：重建公式、多尺度基、初始方案全部来自传统；
网络只提供"每个位置该用什么权重"的判断。

结果写入 结果/审计/coefnet_v3.txt
"""
import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from tqdm import tqdm

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"

CROP = 512
DOWN = 64
SIGMAS = (8, 16, 32, 64)
# 传统统计系数（来自 v1 学到的各尺度平均权重），作为网络初始状态
COEF_INIT = (0.0253, 0.0327, 0.0173, 0.0128)
EPOCHS = 45
BATCH = 6
LR = 2e-4
CROP_EVAL = 4
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def multiscale_basis(gray_f32):
    return np.stack([cv2.GaussianBlur(gray_f32, (0, 0), s) for s in SIGMAS], axis=0)


class CoefDS(Dataset):
    def __init__(self, names, inp_dir, gt_dir):
        self.names = names
        self.inp_dir = inp_dir
        self.gt_dir = gt_dir

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        f = self.names[i]
        for _ in range(4):
            I = imread_cn(os.path.join(self.inp_dir, f))
            T = imread_cn(os.path.join(self.gt_dir, f))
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

        gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
        base = multiscale_basis(gray)
        return (torch.from_numpy(If.transpose(2, 0, 1) / 255.0),
                torch.from_numpy(base),
                torch.from_numpy(If.transpose(2, 0, 1)),
                torch.from_numpy(Tf.transpose(2, 0, 1)))


class CoefResNet(nn.Module):
    """ResNet18(预训练) → 1/32，再下采样一次到 1/64 → 输出系数"""

    def __init__(self, nscale=len(SIGMAS)):
        super().__init__()
        bb = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.c1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)
        self.c3 = bb.layer2
        self.c4 = bb.layer3
        self.c5 = bb.layer4                       # 1/32, 512
        self.extra = nn.Sequential(
            nn.Conv2d(512, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(True)
        )                                          # 1/64, 256
        self.head = nn.Conv2d(256, nscale, 1)
        # 关键：初始状态 = 纯传统固定系数方案
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor(COEF_INIT, dtype=torch.float32))

    def forward(self, x):
        h = self.c1(x)
        h = self.c2(h)
        h = self.c3(h)
        h = self.c4(h)
        h = self.c5(h)
        h = self.extra(h)
        return self.head(h)


def build_reflection(coef, basis, out_hw):
    B, K, g, _ = coef.shape
    H, W = out_hw
    up = F.interpolate(coef, size=(H, W), mode="bilinear", align_corners=False)
    return (up * basis).sum(dim=1, keepdim=True)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def tv2(x):
    return (torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
            + torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean())


def main():
    os.makedirs(WDIR, exist_ok=True)
    log = open(os.path.join(OUT, "coefnet_v3.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("乙方案 v3：ResNet18 强骨干 + 传统多尺度基（网络初始=纯传统）")
    P("=" * 84)
    P(f"训练裁剪 {CROP}，下采样 {DOWN} → 系数网格 {CROP // DOWN}×{CROP // DOWN}")
    P(f"初始系数（传统统计值）{COEF_INIT}")

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    ds = CoefDS(tf, TIN, TGT)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = CoefResNet().to(DEV)
    nparam = sum(p.numel() for p in net.parameters())
    P(f"参数量 {nparam:,}（RefNet 12,712,737）")
    P(f"训练 {len(tf)} 对，batch {BATCH}，{EPOCHS} epoch")

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{EPOCHS}", ncols=96, leave=False, unit="batch")
        for Xin, Bs, If, Tf in pbar:
            Xin = Xin.to(DEV, non_blocking=True)
            Bs = Bs.to(DEV, non_blocking=True)
            If = If.to(DEV, non_blocking=True)
            Tf = Tf.to(DEV, non_blocking=True)
            coef = net(Xin)
            R = build_reflection(coef, Bs, (CROP, CROP))
            O = torch.clamp(If - R, 0, 255)
            w = 1.0 + 3.0 * torch.clamp((If - Tf).abs().mean(dim=1, keepdim=True) / 20.0, 0, 1)
            loss_rec = (torch.abs(O - Tf) * w).mean()
            loss = loss_rec + 0.02 * tv2(R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(torch.abs(O - Tf).mean()) * Xin.shape[0]
            cnt += Xin.shape[0]
            pbar.set_postfix(L1=f"{tot / max(cnt, 1):.3f}")
        pbar.close()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s")
        if (ep + 1) % 15 == 0:
            torch.save(net.state_dict(), os.path.join(WDIR, f"coefnet_v3_ep{ep + 1}.pth"))

    torch.save(net.state_dict(), os.path.join(WDIR, "coefnet_v3.pth"))

    # ---------------- 验证 ----------------
    net.eval()
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, new_l, trad_l = [], [], []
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
            c = net(X)
            R = build_reflection(c, Bs, (h, w))[0, 0].cpu().numpy()
            O = np.clip(If - R[:, :, None], 0, 255)

            # 对照：纯传统固定系数（同一组 COEF_INIT，逐图、全图）
            R0 = (np.array(COEF_INIT)[:, None, None] * basis_np).sum(axis=0)
            O0 = np.clip(If - R0[:, :, None], 0, 255)

            Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Oc = O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            O0c = O0[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(float(((Ic - Tc) ** 2).sum()), n))
            new_l.append(psnr(float(((Oc - Tc) ** 2).sum()), n))
            trad_l.append(psnr(float(((O0c - Tc) ** 2).sum()), n))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    new = np.array(new_l)
    trad = np.array(trad_l)
    d = new - base
    dt = trad - base
    strong = base < 24

    P(f"\n{'=' * 70}")
    P("val_300 结果（原分辨率、四周裁 4、全通道 PSNR）")
    P("=" * 70)
    P(f"输入基线            : {base.mean():.3f} dB")
    P(f"纯传统固定系数       : {trad.mean():.3f} dB   ({dt.mean():+.3f})")
    P(f"乙 v3（传统+强网络） : {new.mean():.3f} dB   ({d.mean():+.3f})")
    P(f"提升/持平/变差       : {int((d > 0.1).sum())} / {int((np.abs(d) <= 0.1).sum())} / {int((d < -0.1).sum())}")
    P(f"强档({int(strong.sum())}张)      : {d[strong].mean():+.3f} dB")
    P(f"弱档({int((~strong).sum())}张)     : {d[~strong].mean():+.3f} dB")
    P(f"\n对照：甲 RefNet（纯深度）  = +1.996")
    P(f"     乙 v1/v2              = +0.553 / +0.897")
    P(f"\n总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()