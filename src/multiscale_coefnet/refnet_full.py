# -*- coding: utf-8 -*-
"""
A 方案：全量 5000 对、70 epoch 训练 RefNet

与 refnet_train.py 的区别：
  1. 用 Dataset + DataLoader(num_workers=4)，解决逐张读图的 IO 瓶颈
  2. 全量 5000 对
  3. 每 10 epoch 存一次检查点，防止中途中断全丢
  4. 加了轻微色彩抖动增强

结果写入 结果/审计/refnet_full.txt
"""
import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"

CROP = 256
EPOCHS = 70
BATCH = 16
LR = 3e-4
CROP_EVAL = 4
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


class PairDS(Dataset):
    """反射去除配对数据集：随机裁剪 + 水平翻转 + 轻微亮度抖动"""

    def __init__(self, names, inp_dir, gt_dir):
        self.names = names
        self.inp_dir = inp_dir
        self.gt_dir = gt_dir

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        f = self.names[i]
        rng = np.random
        for _ in range(4):                    # 读失败就重试别的图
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
        y = rng.randint(0, h - CROP + 1)
        x = rng.randint(0, w - CROP + 1)
        I = I[y:y + CROP, x:x + CROP]
        T = T[y:y + CROP, x:x + CROP]
        if rng.rand() < 0.5:
            I, T = I[:, ::-1], T[:, ::-1]
        If = I.astype(np.float32)
        Tf = T.astype(np.float32)
        if rng.rand() < 0.3:                  # 色彩抖动：I 和 T 同步，只改"拍摄条件"
            a = 1.0 + (rng.rand() - 0.5) * 0.1
            b = (rng.rand() - 0.5) * 8.0
            If = np.clip(If * a + b, 0, 255)
            Tf = np.clip(Tf * a + b, 0, 255)
        return (torch.from_numpy(If.transpose(2, 0, 1) / 255.0),
                torch.from_numpy(Tf.transpose(2, 0, 1)))


class RefNet(nn.Module):
    """ResNet18（ImageNet 预训练）+ 轻量解码器，输出单通道反射层"""

    def __init__(self):
        super().__init__()
        bb = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.c1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)      # 1/2,  64
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)           # 1/4,  64
        self.c3 = bb.layer2                                       # 1/8,  128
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
        self.u1 = up(64, 64)
        self.u0 = up(64, 32)
        self.head = nn.Conv2d(32, 1, 1)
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


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def tv(x):
    return (torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
            + torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean())


def evaluate(net, tag, log_lines):
    net.eval()
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, new_l = [], []
    with torch.no_grad():
        for f in vf:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            X = torch.from_numpy(I.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(DEV)
            R = net(X)[0, 0].cpu().numpy()
            O = np.clip(I.astype(np.float32) - R[:, :, None], 0, 255)
            Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Oc = O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(float(((Ic - Tc) ** 2).sum()), n))
            new_l.append(psnr(float(((Oc - Tc) ** 2).sum()), n))
    base = np.array(base_l)
    new = np.array(new_l)
    d = new - base
    strong = base < 24
    lines = [
        f"[{tag}] 基线 {base.mean():.3f}  输出 {new.mean():.3f}  增益 {d.mean():+.3f}  "
        f"提升/持平/变差 {int((d > 0.1).sum())}/{int((np.abs(d) <= 0.1).sum())}/{int((d < -0.1).sum())}  "
        f"强档 {d[strong].mean():+.3f}  弱档 {d[~strong].mean():+.3f}",
    ]
    for s in lines:
        print(s, flush=True)
        log_lines.append(s)
    return new.mean() - base.mean()


def main():
    os.makedirs(WDIR, exist_ok=True)
    log_path = os.path.join(OUT, "refnet_full.txt")
    log = open(log_path, "w", encoding="utf-8")
    lines = []

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()
        lines.append(s)

    P("=" * 80)
    P(f"A 方案：全量训练 RefNet（设备 {DEV}）")
    P("=" * 80)

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    P(f"训练集 {len(tf)} 对，{CROP} 随机裁剪，batch {BATCH}，{EPOCHS} epoch")

    ds = PairDS(tf, TIN, TGT)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = RefNet().to(DEV)
    P(f"参数量 {sum(p.numel() for p in net.parameters()):,}")
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        for X, Y in dl:
            X = X.to(DEV, non_blocking=True)
            Y = Y.to(DEV, non_blocking=True)
            R = net(X)
            O = torch.clamp(X * 255.0 - R, 0, 255)
            loss_rec = torch.abs(O - Y).mean()
            loss = loss_rec + 0.02 * tv(R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(loss_rec) * X.shape[0]
            cnt += X.shape[0]
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s")
        if (ep + 1) % 10 == 0:
            torch.save(net.state_dict(), os.path.join(WDIR, f"refnet_full_ep{ep + 1}.pth"))
            evaluate(net, f"ep{ep + 1}", lines)
            net.train()

    torch.save(net.state_dict(), os.path.join(WDIR, "refnet_full.pth"))
    P("\n最终评估：")
    gain = evaluate(net, "final", lines)
    P(f"\n总增益 {gain:+.3f} dB，总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()