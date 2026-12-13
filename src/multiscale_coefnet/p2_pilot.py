# P2 掩膜网络：直接预测"反射/面纱层的绝对强度" r(x)（灰阶），T = I − r
# 为什么这么定目标：PSNR 最优预测就是条件均值 E[I−T | I]，所以用 L1 回归 (I−T) 的逐像素强度即可，
#   不需要先"分割"再"估计"，一步到位；与之前的逐像素 α*（比值）不同，这里目标有绝对量纲、分布集中。
# 网络比之前大：U-Net 3 层，通道 32/64/128，约 1.7M 参数（NN-A 只有 0.21M）
import os
import sys
import random

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tools import read_img

TR = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\p2_pilot.txt"
CROP = 128
BATCH = 8
EPOCHS = 12
N_TRAIN = 300
N_VAL = 100
SCALE = 60.0          # 目标归一化尺度：把 ±60 灰阶映射到 ±1
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU())


class MaskUNet(nn.Module):
    # 输入 RGB，输出 1 通道 tanh：反射层强度 / 60
    def __init__(self):
        super().__init__()
        self.d1 = conv_block(3, 32)
        self.d2 = conv_block(32, 64)
        self.d3 = conv_block(64, 128)
        self.bn = conv_block(128, 128)
        self.u3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.u3b = conv_block(64 + 128, 64)
        self.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.u2b = conv_block(32 + 64, 32)
        self.u1 = nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.u1b = conv_block(32 + 32, 32)
        self.head = nn.Conv2d(32, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(self.pool(d1))
        d3 = self.d3(self.pool(d2))
        b = self.bn(self.pool(d3))
        u3 = self.u3b(torch.cat([self.u3(b), d3], 1))
        u2 = self.u2b(torch.cat([self.u2(u3), d2], 1))
        u1 = self.u1b(torch.cat([self.u1(u2), d1], 1))
        return torch.tanh(self.head(u1))


class P2Dataset(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        nm = self.names[i]
        I = read_img(os.path.join(TR, nm))
        T = read_img(os.path.join(TG, nm))
        h, w = I.shape[:2]
        if h < CROP or w < CROP:
            s = CROP / min(h, w) + 0.05
            I = cv2.resize(I, None, fx=s, fy=s)
            T = cv2.resize(T, (I.shape[1], I.shape[0]))
            h, w = I.shape[:2]
        y = random.randint(0, h - CROP)
        x = random.randint(0, w - CROP)
        Ic, Tc = I[y:y + CROP, x:x + CROP], T[y:y + CROP, x:x + CROP]
        d = (Ic.astype(np.float32) - Tc.astype(np.float32)).mean(axis=2) / SCALE
        xt = cv2.cvtColor(Ic, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return (torch.from_numpy(xt).permute(2, 0, 1),
                torch.from_numpy(np.clip(d, -1, 1)).float()[None])


def predict(net, I, dev):
    # 全图推理（尺寸补齐到 8 的倍数），返回灰阶强度的逐像素图
    h, w = I.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    Ip = np.pad(I, ((0, ph), (0, pw), (0, 0)), mode="edge")
    x = cv2.cvtColor(Ip, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        out = net(t)[0, 0].cpu().numpy()
    return out[:h, :w] * SCALE


if __name__ == "__main__":
    names = sorted(os.listdir(TR))
    random.Random(0).shuffle(names)
    names = names[:N_TRAIN + N_VAL]
    tr, va = names[:N_TRAIN], names[N_TRAIN:]
    dl = DataLoader(P2Dataset(tr), batch_size=BATCH, shuffle=True, num_workers=4,
                    persistent_workers=True, pin_memory=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MaskUNet().to(dev)
    log("参数 %d，训练 %d 图，验证 %d 图" % (sum(p.numel() for p in net.parameters()), len(tr), len(va)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    # 先把验证集的目标存下来，后面算相关
    val_data = []
    for nm in va:
        I = read_img(os.path.join(TR, nm))
        T = read_img(os.path.join(TG, nm))
        val_data.append((nm, I, T))

    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
                yb = torch.flip(yb, dims=[3])
            opt.zero_grad()
            loss = (net(xb) - yb).abs().mean()
            loss.backward()
            opt.step()
            tot += float(loss) * len(xb)
            cnt += len(xb)
        # 验证：输出方差（是否塌成常数）+ 与真值相关
        net.eval()
        cs, vs, ps, ps0 = [], [], [], []
        for nm, I, T in val_data:
            r = predict(net, I, dev)
            r_true = (I.astype(np.float32) - T.astype(np.float32)).mean(axis=2)
            cs.append(np.corrcoef(r.ravel(), r_true.ravel())[0, 1])
            vs.append(float(r.std()))
            O = np.clip(I.astype(np.float32) - r[:, :, None], 0, 255).astype(np.uint8)
            mse = np.mean((O.astype(np.float32) - T.astype(np.float32)) ** 2)
            mse0 = np.mean((I.astype(np.float32) - T.astype(np.float32)) ** 2)
            ps.append(10 * np.log10(255 ** 2 / max(mse, 1e-9)))
            ps0.append(10 * np.log10(255 ** 2 / max(mse0, 1e-9)))
        log("epoch %2d 训练L1=%.4f | 验证: 输出std=%.2f 相关=%.3f | PSNR %.2f (输入 %.2f) 差 %+.2f"
            % (ep + 1, tot / cnt, np.mean(vs), np.mean(cs), np.mean(ps), np.mean(ps0),
               np.mean(ps) - np.mean(ps0)))
    torch.save(net.state_dict(), r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\p2_pilot.pth")
    log("saved weights/p2_pilot.pth")
    logf.close()
