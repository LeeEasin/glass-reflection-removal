# 阶段4b：训练"剂量回归器"（路线4 里唯一的神经网络，极小）
# 输入：9 个全局统计特征（只用输入图）  输出：剂量 α∈[0,1]
# 传统部分（暗通道）负责"反射在哪、什么形状"，这个小网络只负责"减多少"
# 同时给一个线性岭回归做对照，看神经网络是否真的必要
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import torch
import torch.nn as nn

DATA = r"D:\数字图像处理大作业\反射去除\结果\审计\alpha_train.npz"
WDIR = r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\alpha_train_out.txt"


class AlphaNet(nn.Module):
    # 9 -> 32 -> 16 -> 1，参数量约 900，故意做得很小，避免"用 NN 顶替传统方法"
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1), nn.Sigmoid())

    def forward(self, x):
        return self.net(x).squeeze(-1)


if __name__ == "__main__":
    logf = open(LOG, "w", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    d = np.load(DATA)
    X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(X))
    n_val = len(X) // 10
    val_i, tr_i = perm[:n_val], perm[n_val:]
    mu, sd = X[tr_i].mean(0), X[tr_i].std(0) + 1e-6
    Xn = (X - mu) / sd
    log("数据 %d 条，训练 %d 验证 %d，α 均值 %.3f" % (len(X), len(tr_i), len(val_i), Y.mean()))

    # --- 线性岭回归对照 ---
    A = np.concatenate([Xn[tr_i], np.ones((len(tr_i), 1), np.float32)], axis=1)
    w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ Y[tr_i])
    Av = np.concatenate([Xn[val_i], np.ones((len(val_i), 1), np.float32)], axis=1)
    lin_pred = np.clip(Av @ w, 0, 1)
    log("线性岭回归 验证MAE=%.3f 相关=%.3f"
        % (np.abs(lin_pred - Y[val_i]).mean(), np.corrcoef(lin_pred, Y[val_i])[0, 1]))

    # --- 小网络 ---
    net = AlphaNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    Xt = torch.from_numpy(Xn[tr_i])
    Yt = torch.from_numpy(Y[tr_i])
    Xv = torch.from_numpy(Xn[val_i])
    Yv = torch.from_numpy(Y[val_i])
    bs = 64
    best_mae, best_sd = 9.9, None
    for ep in range(301):
        net.train()
        idx = torch.randperm(len(Xt))
        tot = 0.0
        for b in range(0, len(Xt), bs):
            j = idx[b:b + bs]
            opt.zero_grad()
            loss = lossf(net(Xt[j]), Yt[j])
            loss.backward()
            opt.step()
            tot += float(loss) * len(j)
        if ep % 10 == 0:                       # 每 10 轮看一次验证集，留最好的那一版
            net.eval()
            with torch.no_grad():
                pv = net(Xv).numpy()
            mae = float(np.abs(pv - Yv.numpy()).mean())
            if mae < best_mae:
                best_mae = mae
                best_sd = {k: v.clone() for k, v in net.state_dict().items()}
            if ep % 50 == 0:
                log("epoch %3d trainMSE=%.4f valMAE=%.3f 相关=%.3f"
                    % (ep, tot / len(Xt), mae,
                       np.corrcoef(pv, Yv.numpy())[0, 1] if pv.std() > 1e-9 else 0.0))

    net.load_state_dict(best_sd)               # 回滚到验证集最好的那一版
    os.makedirs(WDIR, exist_ok=True)
    # 校准1（方差匹配）：MSE 回归会把预测压向均值，用验证集上"标签标准差/预测标准差"把它拉回来
    net.eval()
    with torch.no_grad():
        pv = net(Xv).numpy()
    scale = float(Y[val_i].std() / (pv.std() + 1e-6))
    log("校准：预测标准差 %.3f，标签标准差 %.3f，缩放系数 s=%.2f"
        % (pv.std(), Y[val_i].std(), scale))
    torch.save({"sd": net.state_dict(),
                "mu": torch.tensor(mu), "sd_feat": torch.tensor(sd),
                "scale": torch.tensor([scale])},
               os.path.join(WDIR, "alpha_last.pth"))
    net.eval()
    with torch.no_grad():
        pv = net(Xv).numpy()
    log("最终 小网络 验证MAE=%.3f 相关=%.3f"
        % (np.abs(pv - Yv.numpy()).mean(),
           np.corrcoef(pv, Yv.numpy())[0, 1] if pv.std() > 1e-9 else 0.0))
    log("   对照：只用『全图常数 α=均值』的 MAE=%.3f" % np.abs(Y[val_i].mean() - Y[val_i]).mean())
    log("saved " + os.path.join(WDIR, "alpha_last.pth"))
    logf.close()
