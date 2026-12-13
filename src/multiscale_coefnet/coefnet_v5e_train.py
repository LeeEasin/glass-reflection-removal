# -*- coding: utf-8 -*-
"""
v5e：物理增广版（反射换背景 + 强度缩放）

背景：
  v5d（偏置采样 + MSE + 弱 TV）出现"抢东墙补西墙"：
  难 30 张 +0.19，但易 30 张 −1.82（干净图被误减）。
  说明"硬偏置采样"会让网络失去"这张图该不该动"的判断。

v5e 思路：
  - 采样恢复随机（不偏置），保留干净样本
  - 用物理增广"凭空"造强反射样本（按成像模型 I = T + R）：
      * 50% 概率 换背景：I' = T_另一张 + R
      * 50% 概率 调强度：I' = T + a·R，a∈[0.5, 1.5]
  - 损失恢复为 v5b 的配置（加权 L1 + TV 0.005），避免过度激进

输出 结果/审计/coefnet_v5e.txt，权重 coefnet_v5e_corr.pth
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
EPOCHS = 12
BATCH = 6
LR = 8e-5
CROP_EVAL = 4
EVAL_EVERY = 2
WDIR = r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet\weights"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
P_SWAP = 0.5       # 换背景概率
P_SCALE = 0.5      # 强度缩放概率


def crop_at(img, y, x, s=CROP):
    h, w = img.shape[:2]
    if h < s or w < s:
        img = cv2.resize(img, (s, s))
        return img
    return img[y:y + s, x:x + s]


class DSPhys(Dataset):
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
        Ic = I[y:y + CROP, x:x + CROP].astype(np.float32)
        Tc = T[y:y + CROP, x:x + CROP].astype(np.float32)
        if np.random.rand() < 0.5:
            Ic, Tc = Ic[:, ::-1], Tc[:, ::-1]
        R = Ic - Tc                                  # 反射层（物理模型）

        # --- 物理增广 1：换背景（同一反射贴到另一张背景上）---
        if np.random.rand() < P_SWAP:
            j = np.random.randint(len(self.names))
            f2 = self.names[j]
            T2 = imread_cn(os.path.join(TGT, f2))
            if T2 is not None:
                h2, w2 = T2.shape[:2]
                if h2 >= CROP and w2 >= CROP:
                    y2 = np.random.randint(0, h2 - CROP + 1)
                    x2 = np.random.randint(0, w2 - CROP + 1)
                    Tc = T2[y2:y2 + CROP, x2:x2 + CROP].astype(np.float32)
                else:
                    Tc = cv2.resize(T2, (CROP, CROP)).astype(np.float32)

        # --- 物理增广 2：反射强度缩放 ---
        if np.random.rand() < P_SCALE:
            a = np.random.uniform(0.5, 1.5)
        else:
            a = 1.0
        Ic = np.clip(Tc + a * R, 0, 255)

        # 轻微颜色抖动（与之前一致）
        if np.random.rand() < 0.3:
            aa = 1.0 + (np.random.rand() - 0.5) * 0.1
            bb = (np.random.rand() - 0.5) * 8.0
            Ic = np.clip(Ic * aa + bb, 0, 255)
            Tc = np.clip(Tc * aa + bb, 0, 255)

        gray = cv2.cvtColor(np.clip(Ic, 0, 255).astype(np.uint8),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)
        basis = np.stack([cv2.GaussianBlur(gray, (0, 0), s) for s in (8, 16, 32, 64)], 0)
        return (torch.from_numpy(np.ascontiguousarray(Ic.transpose(2, 0, 1) / 255.0)),
                torch.from_numpy(basis),
                torch.from_numpy(np.ascontiguousarray(Ic.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(Tc.transpose(2, 0, 1))))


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
    log = open(os.path.join(OUT, "coefnet_v5e.txt"), "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("=" * 78)
    P("v5e：物理增广（换背景 + 强度缩放），随机采样，L1 + TV 0.005")
    P("=" * 78)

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

    net = CoefNetV5().to(DEV)
    net.corr.load_state_dict(torch.load(os.path.join(WDIR, "coefnet_v5b_corr.pth"),
                                        map_location=DEV, weights_only=True))
    p_h0 = eval_files(net, hard)
    p_e0 = eval_files(net, easy)
    P(f"起点（v5b）：难 30 {p_h0:.3f} / 易 30 {p_e0:.3f}")

    tf = sorted(f for f in os.listdir(TIN) if f.lower().endswith((".jpg", ".png")))
    dl = DataLoader(DSPhys(tf), batch_size=BATCH, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    opt = torch.optim.AdamW(net.corr.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_score, best_ep = p_h0 - 0.5 * abs(p_e0 - 37.536), 0   # 兼顾两端的简易分数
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
            loss = (torch.abs(O - Tf) * w).mean() + 0.005 * tv2(R)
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
            score = ph - 0.5 * abs(pe - 37.536)
            msg += f"  难30 {ph:.3f}  易30 {pe:.3f}"
            if score > best_score:
                best_score, best_ep = score, ep + 1
                torch.save(net.corr.state_dict(), os.path.join(WDIR, "coefnet_v5e_corr.pth"))
                msg += "  ←最优，已保存"
        P(msg)

    if best_ep == 0:
        torch.save(net.corr.state_dict(), os.path.join(WDIR, "coefnet_v5e_corr.pth"))
    P(f"\n最优 ep {best_ep}")
    P(f"总用时 {(time.time() - t0) / 60:.1f} 分钟")
    log.close()


if __name__ == "__main__":
    main()
