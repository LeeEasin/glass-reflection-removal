# -*- coding: utf-8 -*-
"""
D 方案：增益网络 GainNet —— 把"对比度恢复"从手调参数升级为网络估参数

背景（探针 89）：残余误差本质是雾（大气散射模型 I = T·t + A(1−t)），
当前定稿用的对比度恢复是"固定公式 + 手调启发式"（σ/σ_ref、λ=0.5 全局写死）。
v3 的成功哲学是"网络估参数 + 传统公式重建"（+2.447）；
stage2 的失败教训是"让网络回归整幅图 → L1 下学均值 → 保守"（净 +0.04）。

所以本方案：
  1. 网络输出 **1 通道增益网格**（1/64 分辨率，与 v3 系数网格同构）
  2. 重建仍是传统公式：O' = μ + (O − μ)·g，g ∈ [1, 2.5]（只恢复不压低）
  3. 损失直接 L1(O', GT)：网络想降损失就必须在有对比度缺口处输出 g > 1
  4. 初始状态 = 不动（g≈1）→ 训练起点就是"当前定稿方案"

数据：复用 stage2 的 v3 输出缓存（结果/缓存/v3_out/，O 为 uint8）
结果写入 结果/审计/gainnet.txt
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

ROOT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted"
TGT = os.path.join(ROOT, "trian_5k", "transmission_layer")
VGT = os.path.join(ROOT, "val_300_transmission", "transmission_layer")
CACHE = r"D:\数字图像处理大作业\反射去除\结果\缓存\v3_out"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计"
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"

CROP = 512
EPOCHS = 30
BATCH = 8
LR = 2e-4
LOSS_MODE = "mse"   # 第一次用 L1 失败：g 卡在 1.03、L1 六个 epoch 只降 0.02（L1 与 MSE 型增益不对齐）
CROP_EVAL = 4
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

K = 21          # 局部统计窗口（与手工版一致）
T_MIN = 0.45    # t 下限（与手工版一致）
G_HI = 2.5      # 增益上限（与探针 oracle 一致）
A_INIT = -4.0   # head 偏置初值：sigmoid(-4)≈0.018 → g≈1.03（初始≈不动）


def imread_cn(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


# ---------------- GPU 端局部统计（与 cv2.blur 一致的均值滤波） ----------------

def box(x, k=K):
    """可分离均值滤波（k×k），边缘用反射填充近似 cv2.blur"""
    pad = k // 2
    return F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), k, 1)


def local_stats_torch(gray):
    """gray: (B,1,H,W)，返回 mu(B,1,H,W), sd(B,1,H,W)"""
    mu = box(gray)
    var = torch.clamp(box(gray * gray) - mu * mu, min=0)
    return mu, torch.sqrt(var)


def psnr(sse, n):
    return 99.0 if sse <= 1e-9 else 10.0 * np.log10(255.0 * 255.0 * n / sse)


class GainDS(Dataset):
    """从 v3 输出缓存读 (I, O, R, GT)，四元组同步翻转"""

    def __init__(self, names, cache_prefix, gt_dir):
        self.names = names
        self.i_dir = os.path.join(CACHE, cache_prefix + "_input")
        self.o_dir = os.path.join(CACHE, cache_prefix + "_out")
        self.r_dir = os.path.join(CACHE, cache_prefix + "_R")
        self.gt_dir = gt_dir

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        f = self.names[i]
        for _ in range(4):
            I = imread_cn(os.path.join(self.i_dir, f))
            O = imread_cn(os.path.join(self.o_dir, f))
            R = cv2.imdecode(np.fromfile(os.path.join(self.r_dir, f), dtype=np.uint8), -1)
            T = imread_cn(os.path.join(self.gt_dir, f))
            if I is not None and O is not None and R is not None and T is not None and I.shape == T.shape:
                break
            f = self.names[(i + 1) % len(self.names)]
        h, w = I.shape[:2]
        if h < CROP or w < CROP:
            I = cv2.resize(I, (CROP, CROP))
            O = cv2.resize(O, (CROP, CROP))
            R = cv2.resize(R, (CROP, CROP))
            T = cv2.resize(T, (CROP, CROP))
            h = w = CROP
        y = np.random.randint(0, h - CROP + 1)
        x = np.random.randint(0, w - CROP + 1)
        I = I[y:y + CROP, x:x + CROP]
        O = O[y:y + CROP, x:x + CROP]
        R = R[y:y + CROP, x:x + CROP].astype(np.float32) / 5.0   # 缓存时 ×5 存 uint8
        T = T[y:y + CROP, x:x + CROP]
        if np.random.rand() < 0.5:
            I, O, R, T = I[:, ::-1].copy(), O[:, ::-1].copy(), R[:, ::-1].copy(), T[:, ::-1].copy()

        return (torch.from_numpy(I.astype(np.float32).transpose(2, 0, 1)),
                torch.from_numpy(O.astype(np.float32).transpose(2, 0, 1)),
                torch.from_numpy(R[None]),
                torch.from_numpy(T.astype(np.float32).transpose(2, 0, 1)))


class GainResNet(nn.Module):
    """ResNet18(预训练，首层扩到 6 通道) → 1/64 → head 输出增益参数 a
       输入 6 通道 = O/255, R̂/25, μ/255, t̂
       g = 1 + G_HI_ADD * sigmoid(a)，G_HI_ADD = 1.5 → g ∈ [1, 2.5]
    """

    def __init__(self):
        super().__init__()
        bb = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # 首层扩到 6 通道：前 3 通道（O）复制预训练权重，后 3 通道小随机
        w0 = bb.conv1.weight.data.clone()
        c1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            c1.weight[:, :3] = w0
            c1.weight[:, 3:] = w0.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1) * 0.1
        self.c1 = nn.Sequential(c1, bb.bn1, bb.relu)
        self.c2 = nn.Sequential(bb.maxpool, bb.layer1)
        self.c3 = bb.layer2
        self.c4 = bb.layer3
        self.c5 = bb.layer4                       # 1/32
        self.extra = nn.Sequential(
            nn.Conv2d(512, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(True)
        )                                          # 1/64
        self.head = nn.Conv2d(256, 1, 1)
        # 初始状态 = 不动（g≈1）：权重置零 + 偏置压到 sigmoid≈0
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.fill_(A_INIT)

    def forward(self, x):
        h = self.c1(x)
        h = self.c2(h)
        h = self.c3(h)
        h = self.c4(h)
        h = self.c5(h)
        h = self.extra(h)
        return self.head(h)


def tv2(x):
    return (torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
            + torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean())


def build_gain_input(O, R):
    """O(B,3,H,W) float 0-255、R(B,1,H,W) → 6 通道网络输入 + mu（供重建用）"""
    gray = O.mean(dim=1, keepdim=True)
    mu, sd = local_stats_torch(gray)
    # σ_ref：每张图 σ 的 70 分位（与手工版一致）
    q = torch.quantile(sd.flatten(1), 0.70, dim=1)          # (B,)
    q = torch.clamp(q, min=1.0)
    t_hat = torch.clamp(sd / q[:, None, None, None], T_MIN, 1.0)
    x = torch.cat([O / 255.0,
                   R / 25.0,
                   mu / 255.0,
                   t_hat], dim=1)
    return x, mu


def apply_gain(a, O, mu):
    """a: (B,1,h/64,w/64) → g 上采样 → O' = μ + (O−μ)·g"""
    B, _, H, W = O.shape
    g = 1.0 + (G_HI - 1.0) * torch.sigmoid(a)
    g = F.interpolate(g, size=(H, W), mode="bilinear", align_corners=False)
    out = mu + (O - mu) * g
    return torch.clamp(out, 0, 255), g


def main():
    os.makedirs(WDIR, exist_ok=True)
    log = open(os.path.join(OUT, "gainnet.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 84)
    P("D 方案：增益网络 GainNet（网络估增益图 + 传统公式重建）")
    P("=" * 84)
    P(f"输入 6 通道（O, R̂, μ, t̂），输出 1 通道增益网格（1/64），g∈[1,{G_HI}]")
    P(f"重建 O' = μ + (O−μ)·g；初始 g≈1（起点=不动）；损失 L1(O',GT)+0.05·TV(g)")

    tin = os.path.join(CACHE, "train_input")
    tf = sorted(f for f in os.listdir(tin) if f.lower().endswith((".jpg", ".png")))
    ds = GainDS(tf, "train", TGT)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    net = GainResNet().to(DEV)
    nparam = sum(p.numel() for p in net.parameters())
    P(f"参数量 {nparam:,}")
    P(f"训练 {len(tf)} 对（v3 缓存），batch {BATCH}，{EPOCHS} epoch")

    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        tot, cnt, gn = 0.0, 0, 0.0
        pbar = tqdm(dl, desc=f"epoch {ep + 1}/{EPOCHS}", ncols=96, leave=False, unit="batch",
                    disable=not sys.stdout.isatty())
        nb = 0
        for I, O, R, T in pbar:
            I = I.to(DEV, non_blocking=True)
            O = O.to(DEV, non_blocking=True)
            R = R.to(DEV, non_blocking=True)
            T = T.to(DEV, non_blocking=True)
            x, mu = build_gain_input(O, R)
            a = net(x)
            O2, g = apply_gain(a, O, mu)
            # 反射强处加权（与 v3 同款）
            w = 1.0 + 3.0 * torch.clamp((I - T).abs().mean(dim=1, keepdim=True) / 20.0, 0, 1)
            # 损失：MSE 主导（PSNR 即 MSE，且 oracle 增益就是 MSE 最小二乘解；
            # L1 版实测 g 卡在 1.03 —— L1 不奖励"恢复对比度"型的增益）
            mse = ((O2 - T) ** 2 * w).mean() / 100.0
            loss = mse + 0.02 * tv2(g)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tot += float(torch.abs(O2 - T).mean()) * O.shape[0]
            gn += float(g.mean()) * O.shape[0]
            cnt += O.shape[0]
            nb += 1
            pbar.set_postfix(L1=f"{tot / max(cnt, 1):.3f}", g=f"{gn / max(cnt, 1):.2f}")
            # 朴素进度行（供监控窗口解析）
            if nb % 40 == 0:
                print(f"ep {ep + 1}/{EPOCHS} batch {nb}/{len(dl)} L1 {tot / max(cnt, 1):.3f} "
                      f"g {gn / max(cnt, 1):.3f} 用时 {time.time() - t0:.0f}s", flush=True)
        pbar.close()
        sched.step()
        P(f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  g均值 {gn / max(cnt, 1):.3f}  "
          f"用时 {time.time() - t0:.0f}s")
        if (ep + 1) % 5 == 0:
            torch.save(net.state_dict(), os.path.join(WDIR, f"gainnet_ep{ep + 1}.pth"))

    torch.save(net.state_dict(), os.path.join(WDIR, "gainnet.pth"))

    # ---------------- 验证（用 val 缓存，对照 v3 原样 / 固定λ） ----------------
    from probe_contrast_restore import contrast_restore
    net.eval()
    vin = os.path.join(CACHE, "val_input")
    vf = sorted(f for f in os.listdir(vin) if f.lower().endswith((".jpg", ".png")))
    base_l, v3_l, fix_l, gn_l = [], [], [], []
    with torch.no_grad():
        for k, f in enumerate(vf):
            I = imread_cn(os.path.join(CACHE, "val_input", f))
            O = imread_cn(os.path.join(CACHE, "val_out", f)).astype(np.float32)
            Rq = cv2.imdecode(np.fromfile(os.path.join(CACHE, "val_R", f), dtype=np.uint8), -1)
            T = imread_cn(os.path.join(VGT, f))
            if I is None or O is None or Rq is None or T is None or I.shape != T.shape:
                continue
            R = Rq.astype(np.float32) / 5.0

            Ot = torch.from_numpy(O.transpose(2, 0, 1)[None]).to(DEV)
            Rt = torch.from_numpy(R[None][None]).to(DEV)
            x, mu = build_gain_input(Ot, Rt)
            a = net(x)
            O2, g = apply_gain(a, Ot, mu)
            O2 = O2[0].cpu().numpy().transpose(1, 2, 0)

            Ofix = contrast_restore(O, R, 0.5, 21)   # 当前定稿（固定λ=0.5）

            Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            n = Ic.size
            base_l.append(psnr(float(((Ic - Tc) ** 2).sum()), n))
            v3_l.append(psnr(float(((O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64) - Tc) ** 2).sum()), n))
            fix_l.append(psnr(float(((Ofix[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64) - Tc) ** 2).sum()), n))
            gn_l.append(psnr(float(((O2[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64) - Tc) ** 2).sum()), n))
            if (k + 1) % 60 == 0:
                P(f"  验证 {k + 1}/{len(vf)} …")

    base = np.array(base_l)
    v3a = np.array(v3_l)
    fixa = np.array(fix_l)
    gna = np.array(gn_l)
    strong = base < 24

    P(f"\n{'=' * 70}")
    P("val_300 结果（缓存评测，四周裁 4、全通道 PSNR）")
    P("=" * 70)
    for nm, a in [("输入基线", base), ("v3 原样（缓存）", v3a), ("v3+固定λ=0.5", fixa),
                  ("v3+GainNet", gna)]:
        if nm == "输入基线":
            P(f"{nm:20s}: {a.mean():.3f} dB")
        else:
            d = a - base
            P(f"{nm:20s}: {a.mean():.3f} dB ({d.mean():+.3f})  "
              f"强档 {d[strong].mean():+.3f}  变差 {int((d < -0.1).sum())}")
    P(f"\n总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
