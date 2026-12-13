# 阶段5e：训练"去面纱开关"（CNN 二分类）+ 用验证集选决策阈值
# 阈值不是拍的：在验证集上枚举 τ，选"总 ΔPSNR 最大"的那个（等价于收益/代价权衡）
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from stage5d_dose_train import DoseNet

CACHE = r"D:\数字图像处理大作业\反射去除\结果\审计\gate_cache.npz"
W = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\gate_last.pth"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\gate_train.txt"
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


if __name__ == "__main__":
    d = np.load(CACHE)
    X, Y, DET = d["X"], d["Y"], d["DET"]
    n_val = 400
    Xtr = torch.from_numpy(X[n_val:]).permute(0, 3, 1, 2).float() / 255.0
    Xte = torch.from_numpy(X[:n_val]).permute(0, 3, 1, 2).float() / 255.0
    ytr = torch.from_numpy(Y[n_val:])
    yte = Y[:n_val]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DoseNet().to(dev)
    log("样本 %d（正样本 %.0f%%），参数 %d" % (len(X), 100 * Y.mean(), sum(p.numel() for p in net.parameters())))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    # 正样本少，给正样本更大权重
    pw = torch.tensor(float((1 - Y.mean()) / (Y.mean() + 1e-6)), dtype=torch.float32).to(dev)
    lossf = nn.BCELoss(reduction="none")
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=32, shuffle=True)
    best = 0.0
    best_sd, best_tau = None, 0.5
    for ep in range(60):
        net.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            p = net(xb).clamp(1e-4, 1 - 1e-4)
            w = torch.where(yb > 0.5, pw, torch.ones_like(yb))
            loss = (lossf(p, yb) * w).mean()
            loss.backward()
            opt.step()
        if (ep + 1) % 10 == 0:
            net.eval()
            with torch.no_grad():
                p = net(Xte.to(dev)).cpu().numpy()
            # 用验证集选阈值：只保留 p>τ 的图做去面纱，最大化总 ΔPSNR
            best_gain, tau_best = -1e9, 1.0
            for tau in np.arange(0.3, 0.96, 0.05):
                sel = p > tau
                gain = float(DET[:n_val][sel].sum()) / n_val * 1000.0   # 每千张图的净收益
                if gain > best_gain:
                    best_gain, tau_best = gain, float(tau)
            acc = float(((p > tau_best) == (yte > 0.5)).mean())
            log("epoch %2d  τ*=%.2f  净收益/千张=%.1f dB  准确率=%.3f  选中率=%.0f%%"
                % (ep + 1, tau_best, best_gain, acc, 100 * (p > tau_best).mean()))
            if best_gain > best:
                best, best_tau = best_gain, tau_best
                best_sd = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_sd)
    torch.save({"sd": net.state_dict(), "tau": torch.tensor([best_tau])}, W)
    log(">>> 保存：τ*=%.2f，验证集净收益/千张 %.1f dB" % (best_tau, best))
    logf.close()
