# NN 融合门（仅在 oracle 上界有肉时启用）
# 任务：逐像素仲裁"信路线1(R1) 还是信路线2(L1)"
#   输入特征(全为强度量、分辨率鲁棒)：I(3ch) + blur|L2|(1ch) + |R1-L1|灰(1ch) = 5ch
#   监督(精确、逐像素)：w_gt = clip((|R1-T| - |L1-T|)/m, 0, 1)，m=0.05
#     w_gt=1 处 L1 更接近真值(该信路线2的去反射结果)，=0 处该信路线1
#   类别不平衡对策：损失按 |w_gt-0.5|*2 加权 + 采样时强/弱反光图各半
# 流程：build_cache(1/4分辨率, 1500图) -> train -> test 时全分辨率提特征推理
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
from tools import read_img
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from relsmo import relsmo

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
CACHE = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\gate_cache"
LAM, THR = 800.0, 0.02
MARGIN = 0.05


def route1(img):
    M = make_M(img)
    s2, _ = laplacian_l0_zishiying(img, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    return xiufu(s2, M)


def feats_and_label(I, T):
    # 1/4 分辨率直接提特征与标签（强度量分辨率鲁棒；全分辨率算要10小时，探针28修正）
    h, w = I.shape[:2]
    q = (max(w // 4, 64), max(h // 4, 64))
    Iu = cv2.resize(I, q)
    Iq = Iu.astype(np.float32) / 255.0
    Tq = cv2.resize(T, q).astype(np.float32) / 255.0
    R1 = route1(Iu).astype(np.float32) / 255.0
    L1, L2 = relsmo(Iu, lam=LAM, thr=THR)
    L1q = L1.astype(np.float32) / 255.0
    L2q = L2.astype(np.float32) / 255.0
    m2 = cv2.GaussianBlur(np.abs(L2q).mean(axis=2), (0, 0), 2.0)
    d = np.abs(R1 - L1q).mean(axis=2)
    X = np.concatenate([Iq, m2[:, :, None], d[:, :, None]], axis=2)
    e1 = np.abs(R1 - Tq).mean(axis=2)
    e2 = np.abs(L1q - Tq).mean(axis=2)
    wgt = np.clip((e1 - e2) / MARGIN, 0, 1)
    return X.astype(np.float16), wgt.astype(np.float16)


def build_cache(n=600):
    os.makedirs(CACHE, exist_ok=True)
    names = sorted(os.listdir(BL))
    # 强/弱各半：按真值反光能量排序后交错取
    en = []
    for nm in names:
        I = read_img(os.path.join(BL, nm)).astype(np.float32)
        T = read_img(os.path.join(GT, nm)).astype(np.float32)
        en.append((np.abs(I - T).mean(), nm))
    en.sort()
    half = n // 2
    pick = [nm for _, nm in en[:len(en) // 2]][:half] + \
           [nm for _, nm in en[len(en) // 2:]][:half]
    for i, nm in enumerate(pick):
        dst = os.path.join(CACHE, nm.replace(".jpg", ".npz"))
        if os.path.exists(dst):
            continue
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        X, w = feats_and_label(I, T)
        np.savez_compressed(dst, X=X, w=w)
        if (i + 1) % 100 == 0:
            print("cache", i + 1, flush=True)
    print("GATE CACHE DONE", flush=True)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(5, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return self.net(x)


class CacheSet(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        X = d["X"].astype(np.float32)
        w = d["w"].astype(np.float32)
        # 探针30：缓存里各图宽高比不同（256x187/192x256...），batch 无法 stack；
        # 强度量特征对缩放鲁棒，读取时统一 resize 到 256x144
        X = cv2.resize(X, (256, 144))
        w = cv2.resize(w, (256, 144))
        X = torch.from_numpy(X).permute(2, 0, 1)
        w = torch.from_numpy(w)[None]
        return X, w


def train():
    files = [os.path.join(CACHE, f) for f in sorted(os.listdir(CACHE)) if f.endswith(".npz")]
    random.seed(0); random.shuffle(files)
    nva = max(len(files) // 6, 8)          # 约1/6作验证（600张->100张）
    tr, va = files[:-nva], files[-nva:]
    dl = torch.utils.data.DataLoader(CacheSet(tr), 16, shuffle=True)
    dv = torch.utils.data.DataLoader(CacheSet(va), 16)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Gate().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(6):
        net.train()
        for X, w in dl:
            X, w = X.to(dev), w.to(dev)
            p = net(X)
            wt = 1.0 + 30.0 * w          # 探针32：w_gt 极稀疏，轻加权仍塌成全0；正样本重加权
            loss = (wt * (p - w) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            mae = sum((net(X.to(dev)) - w.to(dev)).abs().sum().item() for X, w in dv)
            tot = sum(w.numel() for _, w in dv)
        print("epoch %d val_MAE=%.4f" % (ep + 1, mae / tot), flush=True)
    torch.save(net.state_dict(), r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\gate_last.pth")
    print("GATE TRAIN DONE", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cache", "train"])
    a = ap.parse_args()
    if a.step == "cache":
        build_cache()
    else:
        train()
