# 阶段5c：反射检测器（CNN 版本的"去多少"决策）
# 思路：
#   路线4 的暗通道给出"反射光的空间形状" V̂；
#   真正缺的是逐像素的"该减掉 V̂ 的百分之几"，记作 α*(x)。
#   α*(x) 可以从训练对的真值直接算出来（下面的公式），所以这是有精确监督的稠密回归，
#   不是手工配方造的伪标签（对比 NN-A 的循环论证问题）。
#   α*(x) = clip( <V̂(x), I(x)-T(x)> / ||V̂(x)||² , 0, 1 )
#   含义：把 I−T 投影到 V̂ 方向，得到"这一点的差里有多少确实是反射光"。
# 网络：复用 MiniUNet（0.21M 参数），输出单通道 α 图，sigmoid 保证 0~1。
import os
import sys
import random

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tools import read_img
from stage5_model import MiniUNet
from route4_dcp import veil_estimate

TR = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
WDIR = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\detector_train.txt"
N_IMG = 1500          # 用 1500 张训练（够小网络学，节省时间）
CROP = 128            # 半分辨率下的裁剪尺寸，相当于全分辨率 256
BATCH = 8
EPOCHS = 8
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def make_alpha_star(I, T, V):
    # 逐像素最优剂量 + 权重（V̂ 越强的地方越可信）
    V3 = np.repeat(V[:, :, None], 3, axis=2).astype(np.float32)
    D = I.astype(np.float32) - T.astype(np.float32)
    num = (V3 * D).sum(axis=2)
    den = (V3 * V3).sum(axis=2)
    a = np.clip(num / (den + 1e-4), 0.0, 1.0)
    return a.astype(np.float32), den


class VeilPair(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        nm = self.names[i]
        I = read_img(os.path.join(TR, nm))
        T = read_img(os.path.join(TG, nm))
        # 半分辨率
        I = cv2.resize(I, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        T = cv2.resize(T, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_AREA)
        V = veil_estimate(I, 15, 5.0, 8.0)
        a, w = make_alpha_star(I, T, V)
        h, wd = a.shape
        if h < CROP or wd < CROP:                     # 太小的图先放大
            s = CROP / min(h, wd) + 0.05
            I = cv2.resize(I, None, fx=s, fy=s)
            a = cv2.resize(a, (I.shape[1], I.shape[0]))
            w = cv2.resize(w, (I.shape[1], I.shape[0]))
            h, wd = a.shape
        y = random.randint(0, h - CROP)
        x = random.randint(0, wd - CROP)
        Ic = I[y:y + CROP, x:x + CROP]
        ac = a[y:y + CROP, x:x + CROP]
        wc = w[y:y + CROP, x:x + CROP]
        # 权重归一化到 O(1)，避免极亮区主导
        wc = wc / (wc.mean() + 1e-6)
        wc = np.clip(wc, 0, 5.0)
        xin = cv2.cvtColor(Ic, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (torch.from_numpy(xin).permute(2, 0, 1),
                torch.from_numpy(ac)[None],
                torch.from_numpy(wc.astype(np.float32))[None])


if __name__ == "__main__":
    names = sorted(os.listdir(TR))
    random.Random(0).shuffle(names)
    names = names[:N_IMG]
    n_val = 100
    tr_names, va_names = names[n_val:], names[:n_val]
    ds_tr = VeilPair(tr_names)
    ds_va = VeilPair(va_names)
    dl_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, num_workers=4,
                       persistent_workers=True, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, num_workers=2)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MiniUNet().to(dev)
    log("参数量 %d，训练 %d 图，验证 %d 图" %
        (sum(p.numel() for p in net.parameters()), len(tr_names), len(va_names)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best = 9.9
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        for xb, ab, wb in dl_tr:
            xb, ab, wb = xb.to(dev), ab.to(dev), wb.to(dev)
            opt.zero_grad()
            out = net(xb)
            loss = (wb * (out - ab).abs()).mean() / (wb.mean() + 1e-6)
            loss.backward()
            opt.step()
            tot += float(loss) * len(xb)
            cnt += len(xb)
        net.eval()
        vt, vc = 0.0, 0
        with torch.no_grad():
            for xb, ab, wb in dl_va:
                xb, ab, wb = xb.to(dev), ab.to(dev), wb.to(dev)
                out = net(xb)
                vt += float((wb * (out - ab).abs()).mean() / (wb.mean() + 1e-6)) * len(xb)
                vc += len(xb)
        log("epoch %d train %.4f val %.4f" % (ep + 1, tot / cnt, vt / vc))
        if vt / vc < best:
            best = vt / vc
            os.makedirs(WDIR, exist_ok=True)
            torch.save(net.state_dict(), os.path.join(WDIR, "detector_last.pth"))
            log("  已保存（val 最优 %.4f）" % best)
    log("DONE best val %.4f" % best)
    logf.close()
