# 阶段5d：反射剂量检测器（逐图标量版）
# 为什么改：逐像素 α* 严重不平衡（大部分像素是 0），小 U-Net 直接塌成"全 0"（和 NN-A 同一种坑）。
# 改成"每张图一个剂量"，目标 = 全图 α* 的均值，信号强、分布平滑，且 CNN 能看到整幅图的空间结构。
# 数据：训练集图片缩到 160×160 缓存（省得每个 epoch 重解码），标签单独算一次缓存。
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tools import read_img
from route4_dcp import veil_estimate


def make_alpha_star(I, T, V):
    # 逐像素最优剂量：把 I−T 投影到 V̂ 方向上（含义见 stage5c 文件头）
    V3 = np.repeat(V[:, :, None], 3, axis=2).astype(np.float32)
    D = I.astype(np.float32) - T.astype(np.float32)
    num = (V3 * D).sum(axis=2)
    den = (V3 * V3).sum(axis=2)
    a = np.clip(num / (den + 1e-4), 0.0, 1.0)
    return a.astype(np.float32), den


TR = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
CACHE = r"D:\数字图像处理大作业\反射去除\结果\审计\dose_cache.npz"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\dose_train.txt"
S = 160
N = 5000


class DoseNet(nn.Module):
    # 简单 CNN：4 个卷积块 + 全局平均池化 + 全连接 -> 一个 0~1 的剂量
    # 参数量约 5 万，故意不做深，避免"用大网络顶替传统方法"
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),        # 80
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),       # 40
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),       # 20
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),                        # 20
            nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(),
                                  nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x):
        return self.head(self.f(x)).squeeze(-1)


def build_cache():
    logf = open(LOG, "w", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    names = sorted(os.listdir(TR))
    np.random.RandomState(0).shuffle(names)
    names = names[:N]
    X = np.zeros((N, S, S, 3), np.uint8)
    Y = np.zeros(N, np.float32)
    for i, nm in enumerate(names):
        I = read_img(os.path.join(TR, nm))
        T = read_img(os.path.join(TG, nm))
        V = veil_estimate(I, 15, 5.0, 8.0)
        a, _ = make_alpha_star(I, T, V)
        Y[i] = float(a.mean())
        h, w = I.shape[:2]
        sc = S / min(h, w)
        J = cv2.resize(I, (max(S, int(round(w * sc))), max(S, int(round(h * sc)))))
        y0 = (J.shape[0] - S) // 2
        x0 = (J.shape[1] - S) // 2
        X[i] = J[y0:y0 + S, x0:x0 + S]
        if (i + 1) % 300 == 0:
            log("缓存 %d/%d" % (i + 1, N))
    np.savez_compressed(CACHE, X=X, Y=Y)
    log("缓存完成，剂量标签均值 %.3f 中位 %.3f 最大 %.3f" % (Y.mean(), np.median(Y), Y.max()))
    logf.close()
    return X, Y


if __name__ == "__main__":
    logf = open(LOG, "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    if os.path.exists(CACHE):
        d = np.load(CACHE)
        X, Y = d["X"], d["Y"]
        log("读取缓存 %s" % str(X.shape))
    else:
        X, Y = build_cache()

    n_val = 200
    Xtr = torch.from_numpy(X[n_val:]).permute(0, 3, 1, 2).float() / 255.0
    Xte = torch.from_numpy(X[:n_val]).permute(0, 3, 1, 2).float() / 255.0
    ytr = torch.from_numpy(Y[n_val:])
    yte = torch.from_numpy(Y[:n_val])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DoseNet().to(dev)
    log("参数量 %d" % sum(p.numel() for p in net.parameters()))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=32, shuffle=True)
    best, best_sd = 9.9, None
    for ep in range(60):
        net.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            if torch.rand(1).item() < 0.5:          # 随机水平翻转，简单增广
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            loss = (net(xb) - yb).abs().mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = net(Xte.to(dev)).cpu().numpy()
        mae = float(np.abs(p - Y[:n_val]).mean())
        corr = float(np.corrcoef(p, Y[:n_val])[0, 1])
        if mae < best:
            best = mae
            best_sd = {k: v.clone() for k, v in net.state_dict().items()}
        if (ep + 1) % 10 == 0:
            log("epoch %2d valMAE %.4f 相关 %.3f（常数基线 %.4f）"
                % (ep + 1, mae, corr, float(np.abs(Y[:n_val] - Y[:n_val].mean()).mean())))
    net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        p = net(Xte.to(dev)).cpu().numpy()
    # 校准：MSE/L1 回归会把预测压向均值，用验证集的均值/标准差做一次线性还原
    mean_p, std_p = float(p.mean()), float(p.std())
    mean_y, std_y = float(Y[:n_val].mean()), float(Y[:n_val].std())
    scale = std_y / (std_p + 1e-6)
    shift = mean_y - scale * mean_p
    log("校准：预测均值%.3f 标准差%.3f -> 标签均值%.3f 标准差%.3f；scale=%.2f shift=%.3f"
        % (mean_p, std_p, mean_y, std_y, scale, shift))
    pc = np.clip(p * scale + shift, 0, 1)
    log("校准后相关 %.3f MAE %.4f"
        % (float(np.corrcoef(pc, Y[:n_val])[0, 1]), float(np.abs(pc - Y[:n_val]).mean())))
    log(">>> 最优 valMAE %.4f 相关 %.3f" % (best, float(np.corrcoef(p, Y[:n_val])[0, 1])))
    torch.save({"sd": net.state_dict(),
                "scale": torch.tensor([scale]), "shift": torch.tensor([shift])},
               r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\dosenet_last.pth")
    log("saved weights/dosenet_last.pth")
    logf.close()
