# -*- coding: utf-8 -*-
"""
乙方案：传统多尺度分解为主 + 小网络只输出混合系数

分工设计（这是"传统为主"的关键）：
  传统部分（逐像素图像运算，占全部工作量）：
    1. 对输入 I 做四个尺度的高斯分解 G8 / G16 / G32 / G64
    2. 把网络给出的系数图做双线性上采样到全分辨率
    3. 重建 O = I - Σ α_k · G_k          （α 允许为负，对应 GT 比输入亮的情况）
  网络部分（只做"调度"）：
    输入缩放到 256×256 → 5 层卷积 → 输出 16×16×4 的系数网格
    参数量约 33 万，是 RefNet 的 1/38

物理依据（全部来自前面探针）：
  - 反射是低频平滑层（探针69：sigma=2 即可拟合 92% 能量）
  - 反射平均只有 4 灰阶、局部最大 24 灰阶
  - 因此把反射层参数化为"多尺度平滑基的线性组合"是合理的
  - 网络不需要生成任何纹理，只需要判断"每个尺度在该位置该用多大权重"

结果写入 结果/审计/coefnet.txt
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

CROP = 256
NET_IN = 256          # 网络输入边长
GRID = 16             # 输出的系数网格边长
SIGMAS = (8, 16, 32, 64)
EPOCHS = 60
BATCH = 16
LR = 1e-3
CROP_EVAL = 4
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def multiscale_basis(img_f32):
    """传统多尺度分解：返回 4 个尺度的低频层，形状 (4,H,W)，灰阶单位"""
    out = []
    for s in SIGMAS:
        out.append(cv2.GaussianBlur(img_f32, (0, 0), s))
    return np.stack(out, axis=0)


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
        base = multiscale_basis(gray)                 # (4,CROP,CROP) 灰阶
        net_in = cv2.resize(If, (NET_IN, NET_IN), interpolation=cv2.INTER_AREA)
        return (torch.from_numpy(net_in.transpose(2, 0, 1) / 255.0),
                torch.from_numpy(base),
                torch.from_numpy(If.transpose(2, 0, 1)),
                torch.from_numpy(Tf.transpose(2, 0, 1)))


class CoefNet(nn.Module):
    """只输出系数网格的小网络：256×256 → 16×16×4"""

    def __init__(self, ngrid=GRID, nscale=len(SIGMAS)):
        super().__init__()
        self.nscale = nscale

        def blk(cin, cout, stride=2):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride, 1), nn.BatchNorm2d(cout), nn.ReLU(True),
                nn.Conv2d(cout, cout, 3, 1, 1), nn.BatchNorm2d(cout), nn.ReLU(True),
            )
        self.b1 = blk(3, 32)          # 128
        self.b2 = blk(32, 64)         # 64
        self.b3 = blk(64, 96)         # 32
        self.b4 = blk(96, 128)        # 16
        self.head = nn.Conv2d(128, nscale, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        # x: (B,3,256,256) → 系数 (B,K,16,16)
        h = self.b4(self.b3(self.b2(self.b1(x))))
        return self.head(h)


def build_reflection(coef, basis, out_hw):
    """
    传统重建：把系数图放大到目标分辨率，乘各尺度基，得到反射层
    coef : (B,K,g,g) torch
    basis: (B,K,H,W) torch  —— 灰阶单位
    """
    B, K, g, _ = coef.shape
    H, W = out_hw
    up = F.interpolate(coef, size=(H, W), mode="bilinear", align_corners=False)
    R = (up * basis).sum(dim=1, keepdim=True)      # (B,1,H,W) 灰阶
    return R


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


def tv2(x):
    return (torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
            + torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean())


def main():
    os.makedirs(WDIR, exist_ok=True)
    log = open(os.path.join(OUT, "coefnet.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("乙方案：传统多尺度分解 + 小网络调度系数")
    P("=" * 84)
    P(f"尺度 {SIGMAS}，系数网格 {GRID}×{GRID}，网络输入 {NET_IN}×{NET_IN}")

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    P(f"训练集 {len(tf)} 对，batch {BATCH}，{EPOCHS} epoch")

    ds = CoefDS(tf, TIN, TGT)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = CoefNet().to(DEV)
    nparam = sum(p.numel() for p in net.parameters())
    P(f"网络参数量 {nparam:,}（RefNet 为 12,712,737，本方案是其 1/{12712737 // nparam}）")
    P("全部逐像素运算（高斯分解、上采样、重建、裁剪）均为传统方法")

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        for Xin, Bs, If, Tf in dl:
            Xin = Xin.to(DEV, non_blocking=True)
            Bs = Bs.to(DEV, non_blocking=True)      # (B,K,H,W) 灰阶
            If = If.to(DEV, non_blocking=True)
            Tf = Tf.to(DEV, non_blocking=True)
            coef = net(Xin)                          # (B,K,g,g)
            R = build_reflection(coef, Bs, (CROP, CROP))   # (B,1,H,W)
            O = torch.clamp(If - R, 0, 255)
            loss_rec = torch.abs(O - Tf).mean()
            loss = loss_rec + 0.02 * tv2(R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(loss_rec) * Xin.shape[0]
            cnt += Xin.shape[0]
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s")
        if (ep + 1) % 20 == 0:
            torch.save(net.state_dict(), os.path.join(WDIR, f"coefnet_ep{ep + 1}.pth"))

    torch.save(net.state_dict(), os.path.join(WDIR, "coefnet.pth"))

    # ---------------- 验证 ----------------
    net.eval()
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_l, new_l = [], []
    coef_abs = []
    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            If = I.astype(np.float32)
            gray = cv2.cvtColor(If, cv2.COLOR_BGR2GRAY)
            basis_np = multiscale_basis(gray)                    # (K,h,w) 灰阶
            net_in = cv2.resize(If, (NET_IN, NET_IN), interpolation=cv2.INTER_AREA)
            X = torch.from_numpy(net_in.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis_np[None]).float().to(DEV)
            c = net(X)                                           # (1,K,g,g)
            R = build_reflection(c, Bs, (h, w))[0, 0].cpu().numpy()
            O = np.clip(If - R[:, :, None], 0, 255)

            Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Oc = O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(float(((Ic - Tc) ** 2).sum()), n))
            new_l.append(psnr(float(((Oc - Tc) ** 2).sum()), n))
            coef_abs.append([float(c[0, j].abs().mean()) for j in range(len(SIGMAS))])
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    new = np.array(new_l)
    d = new - base
    strong = base < 24
    ca = np.array(coef_abs)

    P(f"\n{'=' * 68}")
    P("val_300 结果（原分辨率、四周裁 4、全通道 PSNR）")
    P("=" * 68)
    P(f"输入基线    : {base.mean():.3f} dB")
    P(f"乙方案输出  : {new.mean():.3f} dB")
    P(f"增益        : {d.mean():+.3f} dB")
    P(f"提升/持平/变差: {int((d > 0.1).sum())} / {int((np.abs(d) <= 0.1).sum())} / {int((d < -0.1).sum())}")
    P(f"强档({int(strong.sum())}张): {d[strong].mean():+.3f} dB")
    P(f"弱档({int((~strong).sum())}张): {d[~strong].mean():+.3f} dB")
    P(f"\n各尺度系数的平均绝对值：")
    for j, s in enumerate(SIGMAS):
        P(f"  sigma={s:3d}: {ca[:, j].mean():.4f}")
    P(f"\n对比：RefNet（纯深度，甲方案）= +1.996 dB")
    P(f"     探针74 P3 oracle 上界    = +1.412 dB")
    P(f"\n总用时 {(time.time() - t0) / 60:.1f} 分钟")

    log.close()


if __name__ == "__main__":
    main()