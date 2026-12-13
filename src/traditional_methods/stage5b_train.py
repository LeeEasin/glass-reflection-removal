# 阶段5b：端到端训练参数网络（穿过可微 HQS）
# 损失 = L1(输出, 真值T) + 0.2*L1(梯度)；数据 = OpenRR-5k 训练对 + 手工M作条件
# 日志直接写文件（conda run 会缓冲 stdout，之前查不到进度）
import os
import random
import time
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from tools import read_img
from stage2_zishiying import make_M
from stage5b_model import ParamNet, sobel_E
from stage5b_unroll import UnrolledHQS

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
SAVE = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights"
LOG = r"D:\数字图像处理大作业\实验记录\nnB_train_log.txt"
os.makedirs(SAVE, exist_ok=True)

EPOCHS = 8
BATCH = 4
CROP = 256
LR = 1e-4        # 暖启动上做微调，学习率要小


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


class PairData(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        nm = self.names[i]
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        h, w = I.shape[:2]
        if h < CROP or w < CROP:
            s = max(CROP / h, CROP / w)
            nw, nh = int(w * s) + 1, int(h * s) + 1
            I = cv2.resize(I, (nw, nh))
            T = cv2.resize(T, (nw, nh))
            h, w = I.shape[:2]
        y = random.randint(0, h - CROP)
        x = random.randint(0, w - CROP)
        I = I[y:y + CROP, x:x + CROP]
        T = T[y:y + CROP, x:x + CROP]
        M = make_M(I)                    # 手工M作条件输入（与NN-A质量解耦）
        It = torch.from_numpy(I.astype(np.float32) / 255.0).permute(2, 0, 1)
        Tt = torch.from_numpy(T.astype(np.float32) / 255.0).permute(2, 0, 1)
        Mt = torch.from_numpy(M.astype(np.float32))[None]
        return It, Tt, Mt


def grad_l1(a, b):
    # 简单的 x/y 差分 L1，鼓励边缘对齐
    dx = (a[:, :, :, 1:] - a[:, :, :, :-1]) - (b[:, :, :, 1:] - b[:, :, :, :-1])
    dy = (a[:, :, 1:, :] - a[:, :, :-1, :]) - (b[:, :, 1:, :] - b[:, :, :-1, :])
    return dx.abs().mean() + dy.abs().mean()


def main():
    names = sorted(os.listdir(BL))
    random.seed(42)
    random.shuffle(names)
    train_names, val_names = names[:4800], names[4800:]
    dl = DataLoader(PairData(train_names), batch_size=BATCH, shuffle=True, num_workers=0)
    dv = DataLoader(PairData(val_names), batch_size=BATCH, shuffle=False, num_workers=0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device: %s" % dev)
    net = ParamNet().to(dev)
    hqs = UnrolledHQS(K=4).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    for ep in range(EPOCHS):
        net.train()
        tot, nb = 0.0, 0
        t0 = time.time()
        for It, Tt, Mt in dl:
            It, Tt, Mt = It.to(dev), Tt.to(dev), Mt.to(dev)
            E = sobel_E(It)
            lam = net(It, Mt, E)
            out, _ = hqs(It, lam)
            loss = (out - Tt).abs().mean() + 0.2 * grad_l1(out, Tt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)   # 防崩：梯度裁剪
            opt.step()
            tot += loss.item()
            nb += 1
        # 留出200对的 L1（和训练同口径）
        net.eval()
        vtot, vb = 0.0, 0
        with torch.no_grad():
            for It, Tt, Mt in dv:
                It, Tt, Mt = It.to(dev), Tt.to(dev), Mt.to(dev)
                lam = net(It, Mt, sobel_E(It))
                out, _ = hqs(It, lam)
                vtot += (out - Tt).abs().mean().item()
                vb += 1
        log("epoch %d train_L1=%.5f val_L1=%.5f (%.0fs)" % (ep + 1, tot / nb, vtot / vb, time.time() - t0))
        torch.save(net.state_dict(), os.path.join(SAVE, "nnB_last.pth"))
    log("TRAIN DONE")


if __name__ == "__main__":
    main()
