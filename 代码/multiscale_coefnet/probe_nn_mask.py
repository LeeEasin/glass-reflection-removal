# -*- coding: utf-8 -*-
"""
探针：神经网络能不能定位反射区？

背景：传统手工特征全部失效（最优 AUC 0.607，见 deeper_features.txt）。
但深度网络有两个传统特征拿不到的东西：
  1. 大感受野 → 能看到"这块和周围不一样"
  2. 语义先验 → 能认出"这是玻璃窗/水面"，从而知道该处可能有反射

本实验就是测这个：训一个小 U-Net 预测"反射强度图"，
在 val_300 上算逐像素 AUC 与 IoU，和传统特征的 0.69 直接对比。

标签：soft mask = clip(mean|I-T| / 20, 0, 1)
  用连续值而不是二分类，避免之前 stage5c 的塌陷（目标 90% 为 0）
损失：加权 L1，目标值大的像素权重高

规模刻意做小，只回答"有没有信号"，不做最终交付。
结果写入 结果/审计/nn_mask_pilot.txt
"""
import os
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TIN = os.path.join(ROOT, "trian_5k", "blended")
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VIN = os.path.join(ROOT, "val_300_blended", "val_300", "blended")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"

CROP = 128
N_TRAIN = 800
N_VAL = 120
EPOCHS = 24
BATCH = 8
LR = 1e-3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


class UNetSmall(nn.Module):
    """4 层下采样 + 4 层上采样，带 skip connection"""

    def __init__(self):
        super().__init__()

        def blk(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            )

        self.d1 = blk(3, 24)
        self.d2 = blk(24, 48)
        self.d3 = blk(48, 96)
        self.d4 = blk(96, 160)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(160, 96, 2, stride=2)
        self.c3 = blk(192, 96)
        self.u2 = nn.ConvTranspose2d(96, 48, 2, stride=2)
        self.c2 = blk(96, 48)
        self.u1 = nn.ConvTranspose2d(48, 24, 2, stride=2)
        self.c1 = blk(48, 24)
        self.out = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        a1 = self.d1(x)
        a2 = self.d2(self.pool(a1))
        a3 = self.d3(self.pool(a2))
        a4 = self.d4(self.pool(a3))
        b3 = self.c3(torch.cat([self.u3(a4), a3], 1))
        b2 = self.c2(torch.cat([self.u2(b3), a2], 1))
        b1 = self.c1(torch.cat([self.u1(b2), a1], 1))
        return torch.sigmoid(self.out(b1))


def make_pair(ip, gp, rng=None, train=True):
    """读一对图，返回 (输入归一化, 软mask)"""
    I = imread_cn(ip)
    T = imread_cn(gp)
    if I is None or T is None or I.shape != T.shape:
        return None
    h, w = I.shape[:2]
    if h < CROP or w < CROP:
        return None
    if train:
        y = np.random.randint(0, h - CROP + 1)
        x = np.random.randint(0, w - CROP + 1)
        I = I[y:y + CROP, x:x + CROP]
        T = T[y:y + CROP, x:x + CROP]
        if rng is not None and rng.rand() < 0.5:
            I = I[:, ::-1]
            T = T[:, ::-1]
    else:
        # 验证：缩到固定尺寸，保持整图信息
        I = cv2.resize(I, (256, 256), interpolation=cv2.INTER_AREA)
        T = cv2.resize(T, (256, 256), interpolation=cv2.INTER_AREA)

    d = np.abs(I.astype(np.float32) - T.astype(np.float32)).mean(axis=2)
    m = np.clip(d / 20.0, 0, 1)
    return (I.astype(np.float32) / 255.0).transpose(2, 0, 1), m[None]


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def auc_score(score, label):
    s = score.ravel().astype(np.float64)
    y = label.ravel().astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def main():
    log = open(os.path.join(OUT, "nn_mask_pilot.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 80)
    P(f"神经网络定位反射区（设备 {DEV}）")
    P("=" * 80)

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    rng_np = np.random.RandomState(3)
    pick_tr = rng_np.choice(len(tf), size=min(N_TRAIN, len(tf)), replace=False)
    train_files = [tf[i] for i in sorted(pick_tr)]

    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    rng_np2 = np.random.RandomState(5)
    pick_va = rng_np2.choice(len(vf), size=min(N_VAL, len(vf)), replace=False)
    val_files = [vf[i] for i in sorted(pick_va)]

    P(f"训练 {len(train_files)} 对（{CROP}×{CROP} 随机裁剪），验证 {len(val_files)} 张（整图缩到 256）")

    net = UNetSmall().to(DEV)
    nparam = sum(p.numel() for p in net.parameters())
    P(f"网络参数 {nparam:,}")

    opt = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.RandomState(9)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        idx = rng.permutation(len(train_files))
        tot, cnt = 0.0, 0
        for b in range(0, len(idx), BATCH):
            xs, ys = [], []
            for j in idx[b:b + BATCH]:
                r = make_pair(os.path.join(TIN, train_files[j]),
                              os.path.join(TGT, train_files[j]), rng=rng, train=True)
                if r is None:
                    continue
                xs.append(r[0])
                ys.append(r[1])
            if not xs:
                continue
            X = torch.from_numpy(np.stack(xs)).to(DEV)
            Y = torch.from_numpy(np.stack(ys)).to(DEV)
            pred = net(X)
            w = 1.0 + 8.0 * Y          # 反射区权重高，避免网络偷懒输出全 0
            loss = (torch.abs(pred - Y) * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(xs)
            cnt += len(xs)
        if (ep + 1) % 4 == 0 or ep == 0:
            P(f"  epoch {ep + 1:2d}/{EPOCHS}  loss {tot / max(cnt, 1):.4f}  "
              f"用时 {time.time() - t0:.0f}s")

    # ---------- 验证 ----------
    net.eval()
    aucs, ious, psnr_in, psnr_out, corr = [], [], [], [], []
    with torch.no_grad():
        for f in val_files:
            r = make_pair(os.path.join(VIN, f), os.path.join(VGT, f), train=False)
            if r is None:
                continue
            X = torch.from_numpy(r[0][None]).to(DEV)
            pred = net(X)[0, 0].cpu().numpy()
            gt_m = r[1][0]

            # 二值标签：真实反射区
            lab = gt_m > 0.4
            if lab.sum() < 500:
                continue
            aucs.append(auc_score(pred, lab))
            # IoU：按面积比例取阈值
            thr = np.percentile(pred, 100 * (1 - lab.mean()))
            predb = pred > thr
            inter = np.logical_and(predb, lab).sum()
            uni = np.logical_or(predb, lab).sum()
            ious.append(float(inter) / max(uni, 1))
            corr.append(float(np.corrcoef(pred.ravel(), gt_m.ravel())[0, 1]))

    P(f"\n{'=' * 60}")
    P(f"验证结果（{len(aucs)} 张）")
    P(f"{'=' * 60}")
    P(f"逐像素 AUC        = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}   （传统特征最好 0.607 / 组合 0.692）")
    P(f"IoU（同面积阈值） = {np.mean(ious):.3f} ± {np.std(ious):.3f}")
    P(f"预测与真值相关    = {np.mean(corr):.3f}")
    P("\n判据：AUC≥0.8 且 IoU≥0.5 才算可用于定位分割；AUC 0.7~0.8 为弱可用")

    log.close()


if __name__ == "__main__":
    main()