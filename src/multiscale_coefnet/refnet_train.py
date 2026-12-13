# -*- coding: utf-8 -*-
"""
预训练骨干回归反射层（替代之前的"从零训 U-Net 预测 mask"）

设计要点（针对之前所有 NN 失败的三个根因）：
  1. 语义先验 → 用 ImageNet 预训练的 ResNet18 做编码器（不再从零训）
  2. 空间变化 → 网络直接输出逐像素反射层 R̂(x,y)，而不是一个全局标量
  3. 不做二分类 → 回归连续值，避免 stage5c 的全 0 塌陷

模型：O = I - R̂，其中 R̂ ∈ [-20, 40] 灰阶
损失：L1(O, T) + 0.02 * TV(R̂)   （TV 项约束 R̂ 平滑，符合探针69 测出的低频特性）

规模：先做可行性验证（1000 对训练 / 25 epoch），通过后再扩到全量。
结果写入 结果/审计/refnet_pilot.txt
"""
import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"

CROP = 256
N_TRAIN = 1000
EPOCHS = 25
BATCH = 6
LR = 3e-4
CROP_EVAL = 4
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(p)


class RefNet(nn.Module):
    """ResNet18 编码器（ImageNet 预训练）+ 轻量解码器，输出单通道反射层"""

    def __init__(self):
        super().__init__()
        bb = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.c1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)      # 1/2, 64
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)           # 1/4, 64
        self.c3 = bb.layer2                                       # 1/8, 128
        self.c4 = bb.layer3                                       # 1/16, 256
        self.c5 = bb.layer4                                       # 1/32, 512

        def up(cin, cout):
            return nn.Sequential(
                nn.ConvTranspose2d(cin, cout, 2, stride=2),
                nn.BatchNorm2d(cout), nn.ReLU(True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            )
        self.u4 = up(512, 256)
        self.u3 = up(256, 128)
        self.u2 = up(128, 64)
        self.u1 = up(64, 64)      # a1 也是 64 通道，必须对齐
        self.u0 = up(64, 32)
        self.head = nn.Conv2d(32, 1, 1)
        # 让初始输出接近 0（不预先减任何东西）
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        a1 = self.c1(x)
        a2 = self.c2(a1)
        a3 = self.c3(a2)
        a4 = self.c4(a3)
        a5 = self.c5(a4)
        b4 = self.u4(a5) + a4
        b3 = self.u3(b4) + a3
        b2 = self.u2(b3) + a2
        b1 = self.u1(b2) + a1
        b0 = self.u0(b1)
        return torch.clamp(self.head(b0), -20.0, 40.0)


def load_pair(ip, gp, train=True, rng=None):
    I = imread_cn(ip)
    T = imread_cn(gp)
    if I is None or T is None or I.shape != T.shape:
        return None
    h, w = I.shape[:2]
    if train:
        if h < CROP or w < CROP:
            return None
        y = np.random.randint(0, h - CROP + 1)
        x = np.random.randint(0, w - CROP + 1)
        I = I[y:y + CROP, x:x + CROP]
        T = T[y:y + CROP, x:x + CROP]
        if rng is not None and rng.rand() < 0.5:
            I, T = I[:, ::-1], T[:, ::-1]
    return I.astype(np.float32), T.astype(np.float32)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def tv(x):
    """各向异性 TV，约束 R̂ 平滑"""
    return (torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
            + torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean())


def main():
    os.makedirs(WDIR, exist_ok=True)
    log = open(os.path.join(OUT, "refnet_pilot.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P(f"预训练骨干回归反射层  （设备 {DEV}）")
    P("=" * 80)

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng_np = np.random.RandomState(17)
    pick = rng_np.choice(len(tf), size=min(N_TRAIN, len(tf)), replace=False)
    train_files = [tf[i] for i in sorted(pick)]
    P(f"训练 {len(train_files)} 对，{CROP} 随机裁剪，{EPOCHS} epoch")

    net = RefNet().to(DEV)
    nparam = sum(p.numel() for p in net.parameters())
    P(f"参数量 {nparam:,}（其中 ResNet18 预训练部分 11.2M）")

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    rng = np.random.RandomState(31)
    t0 = time.time()

    for ep in range(EPOCHS):
        net.train()
        idx = rng.permutation(len(train_files))
        tot, cnt = 0.0, 0
        for b in range(0, len(idx), BATCH):
            xs, ys = [], []
            for j in idx[b:b + BATCH]:
                r = load_pair(os.path.join(TIN, train_files[j]),
                              os.path.join(TGT, train_files[j]), train=True, rng=rng)
                if r is None:
                    continue
                xs.append(r[0].transpose(2, 0, 1) / 255.0)
                ys.append(r[1].transpose(2, 0, 1))
            if not xs:
                continue
            X = torch.from_numpy(np.stack(xs)).float().to(DEV)
            Y = torch.from_numpy(np.stack(ys)).float().to(DEV)
            R = net(X)                                  # (B,1,H,W) 灰阶单位
            O = torch.clamp(X * 255.0 - R, 0, 255)      # 三通道减同一个 R
            loss_rec = torch.abs(O - Y).mean()
            loss = loss_rec + 0.02 * tv(R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(loss_rec) * len(xs)
            cnt += len(xs)
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  "
              f"用时 {time.time() - t0:.0f}s")

    # ---------------- 验证：原分辨率整图 ----------------
    torch.save(net.state_dict(), os.path.join(WDIR, "refnet_pilot.pth"))
    net.eval()
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, new_l = [], []
    R_stats = []
    t1 = time.time()

    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            # 原分辨率前向（ResNet18 全卷积，尺寸任意）
            X = torch.from_numpy(I.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(DEV)
            R = net(X)[0, 0].cpu().numpy()
            O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
            R_stats.append((float(R.mean()), float(R.max()), float(R.min())))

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
    Rs = np.array(R_stats)

    P(f"\n{'=' * 64}")
    P("val_300 结果（原分辨率、四周裁 4 像素、全通道 PSNR）")
    P("=" * 64)
    P(f"输入基线     : {base.mean():.3f} dB")
    P(f"RefNet 输出  : {new.mean():.3f} dB")
    P(f"增益         : {d.mean():+.3f} dB")
    P(f"提升/持平/变差: {int((d > 0.1).sum())} / {int((np.abs(d) <= 0.1).sum())} / {int((d < -0.1).sum())}")
    P(f"强档({int(strong.sum())}张): {d[strong].mean():+.3f} dB")
    P(f"弱档({int((~strong).sum())}张): {d[~strong].mean():+.3f} dB")
    P(f"\n预测反射层 R̂：均值 {Rs[:, 0].mean():.2f}，"
      f"最大 {Rs[:, 1].mean():.2f}，最小 {Rs[:, 2].mean():.2f} 灰阶")
    P(f"验证耗时 {time.time() - t1:.0f}s")

    with open(os.path.join(OUT, "refnet_pilot_eval.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"baseline {base.mean():.3f}\nrefnet {new.mean():.3f}\ngain {d.mean():+.3f}\n"
                 f"strong {d[strong].mean():+.3f}\nweak {d[~strong].mean():+.3f}\n")

    log.close()


if __name__ == "__main__":
    main()