# P2b：和小规模实验唯一的区别——**整图输入**（不再 128 裁剪）
# 理由：面纱是整幅尺度的低频层，128×128 裁剪的网络感受野看不到它；这里把整图缩到 192×192 一起送进去
# 其余（目标、损失、网络、判据）与 p2_pilot 完全一致，属于单变量对照实验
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
from p2_pilot import MaskUNet, SCALE

TR = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\p2b_global.txt"
S = 192
BATCH = 8
EPOCHS = 10
N_TRAIN = 300
N_VAL = 100
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def load_pair(nm):
    I = read_img(os.path.join(TR, nm))
    T = read_img(os.path.join(TG, nm))
    I = cv2.resize(I, (S, S), interpolation=cv2.INTER_AREA)
    T = cv2.resize(T, (S, S), interpolation=cv2.INTER_AREA)
    d = (I.astype(np.float32) - T.astype(np.float32)).mean(axis=2) / SCALE
    x = cv2.cvtColor(I, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (torch.from_numpy(x).permute(2, 0, 1),
            torch.from_numpy(np.clip(d, -1, 1)).float()[None], I, T)


class DS(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        x, y, _, _ = load_pair(self.names[i])
        if random.random() < 0.5:
            x = torch.flip(x, dims=[2])
            y = torch.flip(y, dims=[2])
        return x, y


if __name__ == "__main__":
    names = sorted(os.listdir(TR))
    random.Random(0).shuffle(names)
    names = names[:N_TRAIN + N_VAL]
    tr, va = names[:N_TRAIN], names[N_TRAIN:]
    dl = DataLoader(DS(tr), batch_size=BATCH, shuffle=True, num_workers=4,
                    persistent_workers=True, pin_memory=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MaskUNet().to(dev)
    log("整图版：参数 %d，输入 %d×%d，训练 %d / 验证 %d" %
        (sum(p.numel() for p in net.parameters()), S, S, len(tr), len(va)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    val_data = [load_pair(nm) for nm in va]
    for ep in range(EPOCHS):
        net.train()
        tot, cnt = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = (net(xb) - yb).abs().mean()
            loss.backward()
            opt.step()
            tot += float(loss) * len(xb)
            cnt += len(xb)
        net.eval()
        cs, vs, ps, ps0 = [], [], [], []
        with torch.no_grad():
            for x, y, I, T in val_data:
                r = net(x[None].to(dev))[0, 0].cpu().numpy() * SCALE
                r_true = I.astype(np.float32).mean(axis=2) - T.astype(np.float32).mean(axis=2)
                cs.append(np.corrcoef(r.ravel(), r_true.ravel())[0, 1])
                vs.append(float(r.std()))
                O = np.clip(I.astype(np.float32) - r[:, :, None], 0, 255)
                ps.append(10 * np.log10(255 ** 2 / max(np.mean((O - T) ** 2), 1e-9)))
                ps0.append(10 * np.log10(255 ** 2 / max(np.mean((I.astype(np.float32) - T) ** 2), 1e-9)))
        log("epoch %2d 训练L1=%.4f | 验证: std=%.2f 相关=%.3f | PSNR %.2f (输入 %.2f) 差 %+.2f"
            % (ep + 1, tot / cnt, np.mean(vs), np.mean(cs), np.mean(ps), np.mean(ps0),
               np.mean(ps) - np.mean(ps0)))
    torch.save(net.state_dict(), r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\p2b_global.pth")
    log("saved")
    logf.close()
