# -*- coding: utf-8 -*-
"""
乙方案改进版：原分辨率输入 + 全卷积系数网络（下采样 64 倍）

针对第一版失败的根因：
  第一版把整图 resize 到 256 再预测 16×16 系数 —— 每个系数只对应缩略图上
  16 个像素的信息，严重不足。RefNet 用的是原分辨率，信息量差 16 倍。

本版：
  训练用原分辨率 512 裁剪 → 网络下采样 6 次 → 输出 8×8 系数（每块 64 原像素）
  推理用原分辨率 1024 整图   → 同一下采样倍率        → 输出 16×16 系数
  两者"每块对应 64 个原像素"完全一致，尺度不漂移。

传统部分仍占全部逐像素运算：
  四尺度高斯分解、系数双线性上采样、重建 O = I − ΣαₖGₖ、clamp

网络参数量约 1.35M（RefNet 的 1/9），只负责输出系数。

结果写入 结果/审计/coefnet_v2.txt
"""
import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"

CROP = 512
DOWN = 64                 # 网络总下采样倍率；512→8，1024→16
SIGMAS = (8, 16, 32, 64)
EPOCHS = 50
BATCH = 8
LR = 1e-3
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
        base = multiscale_basis(gray)                       # (4,512,512)
        return (torch.from_numpy(If.transpose(2, 0, 1) / 255.0),
                torch.from_numpy(base),
                torch.from_numpy(If.transpose(2, 0, 1)),
                torch.from_numpy(Tf.transpose(2, 0, 1)))


class CoefNetV2(nn.Module):
    """全卷积，总下采样 64 倍，输出 4 通道系数"""

    def __init__(self, nscale=len(SIGMAS)):
        super().__init__()

        def blk(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, 2, 1), nn.BatchNorm2d(cout), nn.ReLU(True),
                nn.Conv2d(cout, cout, 3, 1, 1), nn.BatchNorm2d(cout), nn.ReLU(True),
            )
        self.b1 = blk(3, 32)        # 1/2
        self.b2 = blk(32, 64)       # 1/4
        self.b3 = blk(64, 128)      # 1/8
        self.b4 = blk(128, 192)     # 1/16
        self.b5 = blk(192, 256)     # 1/32
        self.b6 = blk(256, 256)     # 1/64
        self.head = nn.Conv2d(256, nscale, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.b6(self.b5(self.b4(self.b3(self.b2(self.b1(x))))))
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
    log = open(os.path.join(OUT, "coefnet_v2.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("乙方案改进版：原分辨率输入 + 全卷积系数网络")
    P("=" * 84)
    P(f"训练裁剪 {CROP}，下采样 {DOWN} 倍 → 系数网格 {CROP // DOWN}×{CROP // DOWN}")
    P(f"推理 1024 整图 → 系数网格 {1024 // DOWN}×{1024 // DOWN}（每块均对应 64 原像素）")

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    ds = CoefDS(tf, TIN, TGT)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = CoefNetV2().to(DEV)
    nparam = sum(p.numel() for p in net.parameters())
    P(f"网络参数量 {nparam:,}（RefNet 12,712,737，本方案为其 1/{12712737 // nparam}）")
    P(f"训练 {len(tf)} 对，batch {BATCH}，{EPOCHS} epoch")

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        for Xin, Bs, If, Tf in dl:
            Xin = Xin.to(DEV, non_blocking=True)
            Bs = Bs.to(DEV, non_blocking=True)
            If = If.to(DEV, non_blocking=True)
            Tf = Tf.to(DEV, non_blocking=True)
            coef = net(Xin)
            R = build_reflection(coef, Bs, (CROP, CROP))
            O = torch.clamp(If - R, 0, 255)
            # 加权：反射强的地方权重高，迫使网络在关键区域学准
            w = 1.0 + 4.0 * torch.clamp((If - Tf).abs().mean(dim=1, keepdim=True) / 20.0, 0, 1)
            loss_rec = (torch.abs(O - Tf) * w).mean()
            loss = loss_rec + 0.02 * tv2(R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(torch.abs(O - Tf).mean()) * Xin.shape[0]
            cnt += Xin.shape[0]
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s")

    torch.save(net.state_dict(), os.path.join(WDIR, "coefnet_v2.pth"))

    # ---------------- 验证 ----------------
    net.eval()
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, new_l = [], []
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

            Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Oc = O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(float(((Ic - Tc) ** 2).sum()), n))
            new_l.append(psnr(float(((Oc - Tc) ** 2).sum()), n))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    new = np.array(new_l)
    d = new - base
    strong = base < 24

    P(f"\n{'=' * 68}")
    P("val_300 结果（原分辨率、四周裁 4、全通道 PSNR）")
    P("=" * 68)
    P(f"输入基线    : {base.mean():.3f} dB")
    P(f"乙方案v2    : {new.mean():.3f} dB")
    P(f"增益        : {d.mean():+.3f} dB")
    P(f"提升/持平/变差: {int((d > 0.1).sum())} / {int((np.abs(d) <= 0.1).sum())} / {int((d < -0.1).sum())}")
    P(f"强档({int(strong.sum())}张): {d[strong].mean():+.3f} dB")
    P(f"弱档({int((~strong).sum())}张): {d[~strong].mean():+.3f} dB")
    P(f"\n对比：甲 RefNet（纯深度）      = +1.996")
    P(f"     乙 v1（缩略图输入）      = +0.553")
    P(f"     16×16 oracle 参数化上限  = +5.376")
    P(f"\n总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()