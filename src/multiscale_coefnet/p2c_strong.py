# P2c：只在"强反射子集"上训练（判断性实验）
# 目的：区分两种可能
#   (a) 网络根本没有能力从 I 里分出反射层 -> 强子集上也学不出来（相关仍很低）
#   (b) 网络有能力，但被 73%~93% 的"无需修改"样本稀释 -> 强子集上相关会明显上去
import os
import sys
import random

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from tools import read_img
from p2_pilot import MaskUNet, P2Dataset, SCALE

TR = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\blended"
TG = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\trian_5k\transmission_layer"
LOG = r"D:\数字图像处理大作业\反射去除\结果\审计\p2c_strong.txt"
CROP = 128
BATCH = 8
EPOCHS = 12
N_TRAIN, N_VAL = 400, 100
logf = open(LOG, "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


if __name__ == "__main__":
    names = sorted(os.listdir(TR))
    random.Random(1).shuffle(names)
    # 先在 1200 张里算反射能量，取最强的 500 张
    cand = names[:1200]
    en = []
    for i, nm in enumerate(cand):
        I = read_img(os.path.join(TR, nm)).astype(np.float32)
        T = read_img(os.path.join(TG, nm)).astype(np.float32)
        en.append((float(np.abs(I - T).mean()), nm))
        if (i + 1) % 300 == 0:
            log("能量扫描 %d/%d" % (i + 1, len(cand)))
    en.sort(reverse=True)
    strong = [nm for _, nm in en[:N_TRAIN + N_VAL]]
    log("强子集能量：最高 %.1f，第 %d 名 %.1f" %
        (en[0][0], N_TRAIN + N_VAL, en[N_TRAIN + N_VAL - 1][0]))
    tr, va = strong[N_VAL:], strong[:N_VAL]
    dl = DataLoader(P2Dataset(tr), batch_size=BATCH, shuffle=True, num_workers=4,
                    persistent_workers=True, pin_memory=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MaskUNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    val_data = []
    for nm in va:
        I = read_img(os.path.join(TR, nm))
        T = read_img(os.path.join(TG, nm))
        val_data.append((I, T))
    log("训练 %d / 验证 %d（全部是强反射图）" % (len(tr), len(va)))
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
        net.eval()
        cs, vs, ps, ps0 = [], [], [], []
        with torch.no_grad():
            for I, T in val_data:
                h, w = I.shape[:2]
                ph, pw = (-h) % 8, (-w) % 8
                Ip = np.pad(I, ((0, ph), (0, pw), (0, 0)), mode="edge")
                x = cv2.cvtColor(Ip, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                r = net(torch.from_numpy(x).permute(2, 0, 1)[None].to(dev))[0, 0].cpu().numpy()[:h, :w] * SCALE
                r_true = I.astype(np.float32).mean(axis=2) - T.astype(np.float32).mean(axis=2)
                cs.append(np.corrcoef(r.ravel(), r_true.ravel())[0, 1])
                vs.append(float(r.std()))
                O = np.clip(I.astype(np.float32) - r[:, :, None], 0, 255)
                ps.append(10 * np.log10(255 ** 2 / max(np.mean((O - T.astype(np.float32)) ** 2), 1e-9)))
                ps0.append(10 * np.log10(255 ** 2 / max(np.mean((I.astype(np.float32) - T) ** 2), 1e-9)))
        log("epoch %2d 训练L1=%.4f | std=%.2f 相关=%.3f | PSNR %.2f (输入 %.2f) 差 %+.2f"
            % (ep + 1, tot / cnt, np.mean(vs), np.mean(cs), np.mean(ps), np.mean(ps0),
               np.mean(ps) - np.mean(ps0)))
    torch.save(net.state_dict(), r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\p2c_strong.pth")
    log("saved")
    logf.close()
