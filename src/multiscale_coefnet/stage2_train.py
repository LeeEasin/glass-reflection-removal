# -*- coding: utf-8 -*-
"""
A 方案：第二级残差网络（级联精修）

结构：
  I, R̂₁ ──> ResNet18(4通道输入) ──> 4 个系数 β
                                        ↓
              ΔR = Σ βₖ · Gₖ(O₁)     （传统多尺度基，作用于第一级输出）
              O₂ = O₁ − ΔR

设计要点：
  1. 输入 4 通道 = 原图 RGB + 第一级的 R̂₁（告诉网络"已经减了多少"）
  2. 输出仍是 4 个系数，传统高斯分解贯穿两级，不是逐像素生成
  3. head 零初始化 → 训练起点 ΔR=0，即 O₂=O₁，网络只学"该补减多少"
  4. 传统部分：4 个高斯分解 + 双线性上采样 + 线性组合 + clamp

训练数据来自 prep_stage2_cache.py 预生成的缓存（避免每批重算 v3）。

结果写入 结果/审计/stage2.txt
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

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"

CROP = 512
DOWN = 64
SIGMAS = (8, 16, 32, 64)
EPOCHS = 40
BATCH = 6
LR = 1e-4
CROP_EVAL = 4
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def multiscale_basis(gray_f32):
    return np.stack([cv2.GaussianBlur(gray_f32, (0, 0), s) for s in SIGMAS], axis=0)


class Stage2DS(Dataset):
    """读缓存：原图 I / 第一级输出 O1 / R̂1 / 真值 T"""

    def __init__(self, tag, names):
        self.tag = tag
        self.names = names
        self.dir_in = os.path.join(CACHE, f"{tag}_input")
        self.dir_out = os.path.join(CACHE, f"{tag}_out")
        self.dir_r = os.path.join(CACHE, f"{tag}_R")
        self.dir_gt = TGT if tag == "train" else VGT

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        f = self.names[i]
        I = imread_cn(os.path.join(self.dir_in, f))
        O1 = imread_cn(os.path.join(self.dir_out, f))
        R1 = imread_cn(os.path.join(self.dir_r, f))
        T = imread_cn(os.path.join(self.dir_gt, f))
        if I is None or O1 is None or R1 is None or T is None:
            # 兜底：返回全零，训练时会被跳过（这里简单处理成用第 0 张）
            f = self.names[0]
            I = imread_cn(os.path.join(self.dir_in, f))
            O1 = imread_cn(os.path.join(self.dir_out, f))
            R1 = imread_cn(os.path.join(self.dir_r, f))
            T = imread_cn(os.path.join(self.dir_gt, f))

        h, w = I.shape[:2]
        if h < CROP or w < CROP:
            I = cv2.resize(I, (CROP, CROP))
            O1 = cv2.resize(O1, (CROP, CROP))
            R1 = cv2.resize(R1, (CROP, CROP))
            T = cv2.resize(T, (CROP, CROP))
            h = w = CROP
        y = np.random.randint(0, h - CROP + 1)
        x = np.random.randint(0, w - CROP + 1)
        I = I[y:y + CROP, x:x + CROP]
        O1 = O1[y:y + CROP, x:x + CROP]
        R1 = R1[y:y + CROP, x:x + CROP]
        T = T[y:y + CROP, x:x + CROP]
        if np.random.rand() < 0.5:
            I, O1, R1, T = I[:, ::-1], O1[:, ::-1], R1[:, ::-1], T[:, ::-1]

        r1 = (R1[:, :, 0].astype(np.float32) / 5.0)          # 还原灰阶
        inp = np.concatenate([I.astype(np.float32) / 255.0,
                              r1[:, :, None] / 255.0], axis=2)   # 4 通道
        O1f = O1.astype(np.float32)
        gray_o1 = cv2.cvtColor(O1, cv2.COLOR_BGR2GRAY).astype(np.float32)
        base = multiscale_basis(gray_o1)                     # 传统基，作用于 O1
        return (torch.from_numpy(inp.transpose(2, 0, 1)),
                torch.from_numpy(base),
                torch.from_numpy(O1f.transpose(2, 0, 1)),
                torch.from_numpy(T.astype(np.float32).transpose(2, 0, 1)))


class Stage2Net(nn.Module):
    """ResNet18（4 通道输入）+ 系数头"""

    def __init__(self, nscale=len(SIGMAS)):
        super().__init__()
        bb = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        old = bb.conv1
        new = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            new.weight[:, :3] = old.weight
            new.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True)   # 第4通道用均值初始化
        self.c1 = nn.Sequential(new, bb.bn1, bb.relu)
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)
        self.c3 = bb.layer2
        self.c4 = bb.layer3
        self.c5 = bb.layer4
        self.extra = nn.Sequential(
            nn.Conv2d(512, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(True)
        )
        self.head = nn.Conv2d(256, nscale, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)      # 起点 ΔR=0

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


def evaluate(net, tag, lines, P):
    """在缓存好的 val 上评估"""
    net.eval()
    vdir_in = os.path.join(CACHE, "val_input")
    vdir_out = os.path.join(CACHE, "val_out")
    vdir_r = os.path.join(CACHE, "val_R")
    files = sorted(f for f in os.listdir(vdir_in) if f.lower().endswith((".jpg", ".png")))
    base_l, s1_l, s2_l = [], [], []
    with torch.no_grad():
        for f in files:
            I = imread_cn(os.path.join(vdir_in, f))
            O1 = imread_cn(os.path.join(vdir_out, f))
            R1 = imread_cn(os.path.join(vdir_r, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            r1 = (R1[:, :, 0].astype(np.float32) / 5.0)
            inp = np.concatenate([I.astype(np.float32) / 255.0,
                                  r1[:, :, None] / 255.0], axis=2)
            gray_o1 = cv2.cvtColor(O1, cv2.COLOR_BGR2GRAY).astype(np.float32)
            base = multiscale_basis(gray_o1)
            X = torch.from_numpy(inp.transpose(2, 0, 1)[None]).float().to(DEV)
            Bs = torch.from_numpy(base[None]).float().to(DEV)
            coef = net(X)
            dR = build_reflection(coef, Bs, (h, w))[0, 0].cpu().numpy()
            O1f = O1.astype(np.float32)
            O2 = np.clip(O1f - dR[:, :, None], 0, 255)

            Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            O1c = O1f[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            O2c = O2[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(float(((Ic - Tc) ** 2).sum()), n))
            s1_l.append(psnr(float(((O1c - Tc) ** 2).sum()), n))
            s2_l.append(psnr(float(((O2c - Tc) ** 2).sum()), n))

    base = np.array(base_l)
    s1 = np.array(s1_l)
    s2 = np.array(s2_l)
    d1 = s1 - base
    d2 = s2 - base
    strong = base < 24
    s = (f"[{tag}] 基线 {base.mean():.3f} | 第一级 {s1.mean():.3f} ({d1.mean():+.3f}) | "
         f"第二级 {s2.mean():.3f} ({d2.mean():+.3f}) | 强档 一级{d1[strong].mean():+.3f} "
         f"二级{d2[strong].mean():+.3f} | 变差 一级{int((d1 < -0.1).sum())} "
         f"二级{int((d2 < -0.1).sum())}")
    print(s, flush=True)
    lines.append(s)
    return d2.mean()


def main():
    os.makedirs(WDIR, exist_ok=True)
    log = open(os.path.join(OUT, "stage2.txt"), "w", encoding="utf-8")
    lines = []

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()
        lines.append(s)

    P("=" * 84)
    P("A 方案：第二级残差网络（级联精修）")
    P("=" * 84)
    P(f"输入 4 通道（RGB + R̂₁），输出 4 个系数，传统基作用于 O₁")
    P(f"训练 {EPOCHS} epoch，batch {BATCH}，lr {LR}")

    tdir = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tdir) if f.lower().endswith((".jpg", ".png")))
    P(f"训练样本 {len(tf)}（来自 v3 缓存）")
    if len(tf) == 0:
        P("错误：缓存为空，请先运行 prep_stage2_cache.py")
        log.close()
        return

    ds = Stage2DS("train", tf)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = Stage2Net().to(DEV)
    P(f"参数量 {sum(p.numel() for p in net.parameters()):,}")
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{EPOCHS}", ncols=96, leave=False,
                    unit="batch", disable=not sys.stdout.isatty())
        nb = len(dl)
        for it, (Xin, Bs, O1f, Tf) in enumerate(pbar):
            Xin = Xin.to(DEV, non_blocking=True)
            Bs = Bs.to(DEV, non_blocking=True)
            O1f = O1f.to(DEV, non_blocking=True)
            Tf = Tf.to(DEV, non_blocking=True)
            dR = build_reflection(net(Xin), Bs, (CROP, CROP))
            O2 = torch.clamp(O1f - dR, 0, 255)
            l1 = torch.abs(O2 - Tf).mean()
            loss = l1 + 0.02 * tv2(dR)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(l1) * Xin.shape[0]
            cnt += Xin.shape[0]
            pbar.set_postfix(L1=f"{tot / max(cnt, 1):.3f}")
            if (it + 1) % 20 == 0 or (it + 1) == nb:
                P(f"  ep {ep + 1}/{EPOCHS}  batch {it + 1}/{nb}  L1 {tot / max(cnt, 1):.3f}  "
                  f"用时 {time.time() - t0:.0f}s")
        pbar.close()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s")
        if (ep + 1) % 10 == 0:
            torch.save(net.state_dict(), os.path.join(WDIR, f"stage2_ep{ep + 1}.pth"))
            evaluate(net, f"ep{ep + 1}", lines, P)
            net.train()

    torch.save(net.state_dict(), os.path.join(WDIR, "stage2.pth"))
    P("\n最终评估：")
    gain = evaluate(net, "final", lines, P)
    P(f"\n第二级净增益（相对第一级）: {gain:+.3f} dB")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()