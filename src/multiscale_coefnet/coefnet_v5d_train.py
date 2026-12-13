# -*- coding: utf-8 -*-
"""
v5d：修正训练目标——偏置采样 + MSE + 弱 TV

依据（探针 99）：
  1. 随机 512 裁剪中 70% 几乎无反射（<5%）→ 网络大部分时间在学"不要动"
  2. 损失用 L1，而评测是 PSNR(MSE)；L1 的最优解是条件中位数，天然保守
  3. TV 正则 0.005 惩罚 R 的梯度 → v5b 的 |∇R̂| 只有真值所需的 16%

改动（结构不变，仍是 v3 冻结 + 12 通道彩色修正）：
  - 采样：60% 概率取"反射最强"的 512 窗口，40% 随机
  - 损失：加权 MSE（/100）替代加权 L1
  - TV：0.005 → 0.001
  - 监控集：val 中输入 PSNR 最差的 30 张（即用户关心的强反射图）

输出 结果/审计/coefnet_v5d.txt，权重 coefnet_v5d_corr.pth
"""
import os
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coefnet_v3_train import imread_cn, tv2, TIN, TGT, VIN, VGT, OUT
from coefnet_v5_train import CoefNetV5, psnr_ab

CROP = 512
EPOCHS = 10
BATCH = 6
LR = 8e-5
CROP_EVAL = 4
EVAL_EVERY = 2
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
P_FOCUS = 0.6      # 60% 概率取反射最强的窗口
TV_W = 0.001


class DSBias(Dataset):
    """偏置采样：优先取反射最强的 512 窗口"""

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
        If = I.astype(np.float32)
        Tf = T.astype(np.float32)
        # 选窗口：偏置到反射最强处
        if np.random.rand() < P_FOCUS:
            Dm = np.abs(If - Tf).mean(2)
            dz = cv2.resize(Dm, (8, 8), interpolation=cv2.INTER_AREA)
            gy, gx = np.unravel_index(np.argmax(dz), dz.shape)
            y = int(np.clip(gy * h / 8 - CROP / 2, 0, h - CROP))
            x = int(np.clip(gx * w / 8 - CROP / 2, 0, w - CROP))
        else:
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
        basis = np.stack([cv2.GaussianBlur(gray, (0, 0), s) for s in (8, 16, 32, 64)], 0)
        return (torch.from_numpy(np.ascontiguousarray(If.transpose(2, 0, 1) / 255.0)),
                torch.from_numpy(basis),
                torch.from_numpy(np.ascontiguousarray(If.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(Tf.transpose(2, 0, 1))))


def eval_files(net, files):
    net.corr.eval()
    p = []
    with torch.no_grad():
        for f in files:
            I = imread_cn(os.path.join(VIN, f))
            T = imread_cn(os.path.join(VGT, f))
            if I is None or T is None or I.shape != T.shape:
                continue
            h, w = I.shape[:2]
            I32 = I.astype(np.float32)
            gray = cv2.cvtColor(I32, cv2.COLOR_BGR2GRAY)
            basis = np.stack([cv2.GaussianBlur(gray, (0, 0), s) for s in (8, 16, 32, 64)], 0)
            X = torch.from_numpy(I32.transpose(2, 0, 1)[None] / 255.0).float().to(DEV)
            Bs = torch.from_numpy(basis[None]).float().to(DEV)
            R = net(X, Bs)
            O = torch.clamp(X * 255.0 - R, 0, 255)[0].permute(1, 2, 0).cpu().numpy()
            Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
            p.append(psnr_ab(O[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64), Tc))
    net.corr.train()
    return float(np.mean(p))


def main():
    log = open(os.path.join(OUT, "coefnet_v5d.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("v5d：偏置采样 + MSE + 弱 TV（修正训练目标）")
    P("=" * 78)

    # 监控集：输入 PSNR 最差的 30 张
    vf = sorted(f for f in os.listdir(VIN) if f.lower().endswith((".jpg", ".png")))
    base_psnr = []
    for f in vf:
        I = imread_cn(os.path.join(VIN, f))
        T = imread_cn(os.path.join(VGT, f))
        if I is None or T is None or I.shape != T.shape:
            continue
        Tc = T[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
        Ic = I[CROP_EVAL:-CROP_EVAL, CROP_EVAL:-CROP_EVAL].astype(np.float64)
        base_psnr.append((psnr_ab(Ic, Tc), f))
    base_psnr.sort()
    hard = [f for _, f in base_psnr[:30]]
    easy = [f for _, f in base_psnr[-30:]]
    P(f"监控集：最难 30 张（输入 {base_psnr[0][0]:.1f}~{base_psnr[29][0]:.1f}）"
      f" / 最简单 30 张（{base_psnr[-30][0]:.1f}~{base_psnr[-1][0]:.1f}）")

    net = CoefNetV5().to(DEV)
    net.corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                        map_location=DEV, weights_only=True))
    p_h0 = eval_files(net, hard)
    p_e0 = eval_files(net, easy)
    P(f"起点（v5b）：难 30 张 {p_h0:.3f} / 易 30 张 {p_e0:.3f}")

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    dl = DataLoader(DSBias(tf), batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    opt = torch.optim.AdamW(net.corr.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_h, best_ep = p_h0, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        net.corr.train()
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
            loss = ((O - Tf) ** 2 * w).mean() / 100.0 + TV_W * tv2(R)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.corr.parameters(), 5.0)
            opt.step()
            tot += float(torch.abs(O - Tf).mean()) * Xin.shape[0]
            cnt += Xin.shape[0]
            pbar.set_postfix(L1=f"{tot / max(cnt, 1):.3f}")
        pbar.close()
        sched.step()
        msg = f"  epoch {ep + 1:2d}/{EPOCHS}  L1 {tot / max(cnt, 1):.3f}  用时 {time.time() - t0:.0f}s"
        if (ep + 1) % EVAL_EVERY == 0:
            ph = eval_files(net, hard)
            pe = eval_files(net, easy)
            msg += f"  难30 {ph:.3f}  易30 {pe:.3f}"
            if ph > best_h:
                best_h, best_ep = ph, ep + 1
                torch.save(net.corr.state_dict(), os.path.join(WDIR, "coefnet_v5d_corr.pth"))
                msg += "  ←最优，已保存"
        P(msg)

    if best_ep == 0:
        torch.save(net.corr.state_dict(), os.path.join(WDIR, "coefnet_v5d_corr.pth"))
    P(f"\n最优 ep {best_ep}：难 30 张 {best_h:.3f}（起点 {p_h0:.3f}）")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
