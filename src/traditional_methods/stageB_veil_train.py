# 方案B（NN-C）：学习"低频面纱"估计器
# 关键：成对数据里面纱的监督是精确的 V_gt = 低通(I - T)，强反光下是强信号、低频、易回归
# （和 NN-A 的弱信号+配方标签困境相反，这是良 posed 任务）
# 网络输入 I，输出面纱 V̂（3通道低频）；传统重组 T = I - V̂（保高频，因为 V̂ 只含低频）
# ----------------------------------------------------------------------------
# 方案B（NN-C）：学习“低频面纱”估计器。
# 网络：VeilNet 小 U-Net（通道 3→16→32→64，三次下采样，转置卷积还原并跳连拼接），
#       输出 3 通道面纱，经 tanh*0.5 限幅到 ±0.5。
# 监督：V_gt = GaussianBlur(I - T, σ=16)，离线预计算为 1/4 分辨率 uint8 存
#       V_gt_cache/<文件名>.npy，读取时 (q-128)/255 解码再放大回全图尺寸。
# 训练：trian_5k 打乱后前 4800 训练、其余验证；随机裁 256×256；L1 loss；
#       Adam(lr=1e-3)，16 epoch，batch 16；每轮覆盖保存 weights/nnC_last.pth。
# 日志：实验记录/nnC_train_log.txt。
# 重组（推理时）：T = I - V̂（V̂ 只含低频，高频细节保留）。
# 说明：路径写死为课程实验环境；复现时需准备 V_gt_cache 或改为在线计算。
# ----------------------------------------------------------------------------
import os
import random
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tools import read_img

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
VC = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\V_gt_cache"
SAVE = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights"
LOG = r"D:\数字图像处理大作业\实验记录\nnC_train_log.txt"
os.makedirs(SAVE, exist_ok=True)

EPOCHS = 16       # batch 翻倍后步数减半，epoch 数补回来
BATCH = 16
CROP = 256
LR = 1e-3
SIGMA = 16      # 面纱的低通尺度，和方案A一致


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


# VeilNet 网络结构：三层下采样编码 + 三次转置卷积上采样（与编码层 concat 跳连），1×1 卷积输出 3 通道面纱，tanh*0.5 限幅。
class VeilNet(nn.Module):
    # 小 U-Net 回归低频面纱；输出不加 sigmoid（面纱可正可负小幅），用 tanh*0.5 限幅
    def __init__(self):
        super().__init__()
        def cb(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(co, co, 3, padding=1), nn.ReLU())
        self.d1 = cb(3, 16); self.d2 = cb(16, 32); self.d3 = cb(32, 64)
        self.b = cb(64, 64)
        self.u3 = nn.ConvTranspose2d(64, 32, 2, stride=2); self.u3b = cb(96, 32)
        self.u2 = nn.ConvTranspose2d(32, 16, 2, stride=2); self.u2b = cb(48, 16)
        self.u1 = nn.ConvTranspose2d(16, 16, 2, stride=2); self.u1b = cb(32, 16)
        self.head = nn.Conv2d(16, 3, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        d1 = self.d1(x); d2 = self.d2(self.pool(d1)); d3 = self.d3(self.pool(d2))
        b = self.b(self.pool(d3))
        u3 = self.u3b(torch.cat([self.u3(b), d3], 1))
        u2 = self.u2b(torch.cat([self.u2(u3), d2], 1))
        u1 = self.u1b(torch.cat([self.u1(u2), d1], 1))
        return torch.tanh(self.head(u1)) * 0.5     # 面纱幅值限在 ±0.5


# 数据集：读取 (I, T) 随机裁 256×256 图块，并读对应缓存的低频面纱监督；返回 (It: 3×256×256 [0,1], Vt: 3×256×256)。
class VeilData(Dataset):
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
        Ic = I[y:y + CROP, x:x + CROP]
        Tc = T[y:y + CROP, x:x + CROP]
        # 面纱监督从缓存读（探针19：sigma16 模糊离线算好，1/4分辨率 uint8）
        Vq = np.load(os.path.join(VC, nm.replace(".jpg", ".npy")))
        V = (Vq.astype(np.float32) - 128.0) / 255.0
        V = cv2.resize(V, (w, h))                    # 面纱是低频，放大无损
        Vc = V[y:y + CROP, x:x + CROP]
        It = torch.from_numpy(Ic.astype(np.float32) / 255.0).permute(2, 0, 1)
        Vt = torch.from_numpy(Vc.transpose(2, 0, 1))
        return It, Vt


# 训练主流程：切分训练/验证集 → 建 DataLoader → 每轮训练并验证 L1 → 记录日志并保存最新权重。
def main():
    names = sorted(os.listdir(BL))
    random.seed(42); random.shuffle(names)
    tr, va = names[:4800], names[4800:]
    dl = DataLoader(VeilData(tr), batch_size=BATCH, shuffle=True,
                    num_workers=4, persistent_workers=True, pin_memory=True)
    dv = DataLoader(VeilData(va), batch_size=BATCH, shuffle=False,
                    num_workers=2, persistent_workers=True, pin_memory=True)
    torch.backends.cudnn.benchmark = True     # 固定尺寸输入，开自动调优
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device: %s" % dev)
    net = VeilNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    for ep in range(EPOCHS):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for It, Vt in dl:
            It, Vt = It.to(dev), Vt.to(dev)
            pred = net(It)
            loss = (pred - Vt).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        net.eval(); vt = 0.0; vb = 0
        with torch.no_grad():
            for It, Vt in dv:
                pred = net(It.to(dev))
                vt += (pred - Vt.to(dev)).abs().mean().item(); vb += 1
        log("epoch %d train_L1=%.5f val_L1=%.5f (%.0fs)" % (ep + 1, tot / nb, vt / vb, time.time() - t0))
        torch.save(net.state_dict(), os.path.join(SAVE, "nnC_last.pth"))
    log("TRAIN DONE")


if __name__ == "__main__":
    main()
