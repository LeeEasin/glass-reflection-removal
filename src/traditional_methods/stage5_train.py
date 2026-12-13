# 阶段5：训练 NN-A，让它学会画反光地图
# 数据：I + 伪真值 M_gt（stage5_zhenzhi 生成）；损失 = BCE + L1
# 用法：conda run -n picture_process python stage5_train.py
import os
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tools import read_img
from stage5_model import MiniUNet

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
MG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\M_gt"
SAVE = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights"
os.makedirs(SAVE, exist_ok=True)

EPOCHS = 15
BATCH = 8
CROP = 256
LR = 1e-3


class PairData(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        nm = self.names[i]
        I = read_img(os.path.join(BL, nm)).astype(np.float32) / 255.0
        # M_gt 是 png，路径无中文问题但 read_img 统一处理更稳；取灰度
        M = read_img(os.path.join(MG, nm.replace(".jpg", ".png")))[:, :, 0].astype(np.float32) / 255.0
        # 探针11：训练集里有比256还小的图（如181x238），裁不出窗口会崩batch；
        # 太小的先等比放大到至少256，再裁
        h, w = M.shape
        if h < CROP or w < CROP:
            s = max(CROP / h, CROP / w)
            nw, nh = int(w * s) + 1, int(h * s) + 1
            I = cv2.resize(I, (nw, nh))
            M = cv2.resize(M, (nw, nh))
            h, w = M.shape
        # 随机裁 256x256，当数据增强（I 和 M 裁同一个窗口）
        y = random.randint(0, max(0, h - CROP))
        x = random.randint(0, max(0, w - CROP))
        I = I[y:y + CROP, x:x + CROP, :]
        M = M[y:y + CROP, x:x + CROP]
        It = torch.from_numpy(I.transpose(2, 0, 1))
        Mt = torch.from_numpy(M).unsqueeze(0)
        return It, Mt


def main():
    names = sorted(os.listdir(BL))
    random.seed(42)
    random.shuffle(names)
    train_names, val_names = names[:4800], names[4800:]
    # 注意：这里的 val 是训练集里留出的200对（看训练收敛用），
    # 最终报告指标用真正的 val_300（stage5_compare）
    dl = DataLoader(PairData(train_names), batch_size=BATCH, shuffle=True, num_workers=0)
    dv = DataLoader(PairData(val_names), batch_size=BATCH, shuffle=False, num_workers=0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    net = MiniUNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    # 探针12：M_gt 约九成像素接近0，普通BCE把网络推向"全预测暗"的平凡解（学到的图全黑）。
    # 改加权BCE：正样本（有反光处）权重 1+3*M_gt，把学习的力气往反光区倾斜
    def wbce(pred, target):
        w = 1.0 + 3.0 * target
        return -(w * target * torch.log(pred + 1e-6) + (1 - target) * torch.log(1 - pred + 1e-6)).mean()

    for ep in range(EPOCHS):
        net.train()
        tot = 0.0
        for It, Mt in dl:
            It, Mt = It.to(dev), Mt.to(dev)
            pred = net(It)
            loss = wbce(pred, Mt) + 0.5 * (pred - Mt).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * It.shape[0]
        # 每轮在留出200对上算 MAE 看收敛
        net.eval()
        mae = 0.0
        cnt = 0
        with torch.no_grad():
            for It, Mt in dv:
                pred = net(It.to(dev))
                mae += (pred - Mt.to(dev)).abs().sum().item()
                cnt += Mt.numel()
        print("epoch %d  train_loss=%.4f  val_MAE=%.4f" % (ep + 1, tot / len(train_names), mae / cnt), flush=True)
        torch.save(net.state_dict(), os.path.join(SAVE, "nnA_last.pth"))
    print("TRAIN DONE")


if __name__ == "__main__":
    main()
