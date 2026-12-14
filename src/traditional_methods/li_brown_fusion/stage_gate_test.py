# NN 融合门测试：全分辨率提特征 -> 门 w -> T = w*L1 + (1-w)*R1
# 与 路线1 / oracle上界 同表（弱6+强6）
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from relsmo import relsmo
from stage_gate import Gate, LAM, THR

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\融合门"
os.makedirs(OUT, exist_ok=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gate = Gate().to(dev)
gate.load_state_dict(torch.load(r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\gate_last.pth",
                                map_location=dev, weights_only=True))
gate.eval()


def route1(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    return xiufu(s2, M)


def gate_fuse(I):
    # 探针31：训练特征是1/4分辨率，测试若用全分辨率特征则分布错位（w全0）；
    # 特征在1/4分辨率提（与训练同口径），门输出 w 再上采样回全分辨率做融合
    R1f = route1(I).astype(np.float32) / 255.0
    L1f, _ = relsmo(I, lam=LAM, thr=THR)
    L1f = L1f.astype(np.float32) / 255.0
    h, w = I.shape[:2]
    q = (max(w // 4, 64), max(h // 4, 64))
    Iq = cv2.resize(I, q)
    R1 = route1(Iq).astype(np.float32) / 255.0
    L1, L2 = relsmo(Iq, lam=LAM, thr=THR)
    L1 = L1.astype(np.float32) / 255.0
    L2 = L2.astype(np.float32) / 255.0
    m2 = cv2.GaussianBlur(np.abs(L2).mean(axis=2), (0, 0), 2.0)
    d = np.abs(R1 - L1).mean(axis=2)
    X = np.concatenate([Iq.astype(np.float32) / 255.0, m2[:, :, None], d[:, :, None]], 2)
    Xt = torch.from_numpy(X).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        wq = gate(Xt)[0, 0].cpu().numpy()
    wf = cv2.resize(wq, (w, h))
    T = wf[:, :, None] * L1f + (1 - wf[:, :, None]) * R1f
    return (np.clip(T, 0, 1) * 255).astype(np.uint8), wf


names = sorted(os.listdir(BL))
energy = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float64)
    T = read_img(os.path.join(GT, nm)).astype(np.float64)
    energy.append((np.abs(I - T).mean(), nm))
energy.sort(reverse=True)
subs = [("weak", names[:6]), ("strong", [nm for _, nm in energy[:6]])]
for tag, sub in subs:
    r1s, gs = [], []
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        R1 = route1(I)
        G, w = gate_fuse(I)
        r1s.append(calc_psnr(R1, T))
        gs.append(calc_psnr(G, T))
        print("%s %s 路线1=%.2f 门融合=%.2f (w均值=%.3f)" %
              (tag, nm, r1s[-1], gs[-1], w.mean()), flush=True)
        if nm == sub[0]:
            panels = [I, R1, G, T]
            tags = ["input", "route1", "gate", "gt"]
            small = []
            for q, tg in zip(panels, tags):
                q = cv2.resize(q, (420, 236))
                cv2.putText(q, tg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                small.append(q)
            save_img(os.path.join(OUT, "gate_%s_%s" % (tag, nm)), np.hstack(small))
            save_img(os.path.join(OUT, "w_%s.png" % nm), (w * 255).astype(np.uint8))
    print("%s 平均 路线1=%.2f 门融合=%.2f" % (tag, np.mean(r1s), np.mean(gs)), flush=True)
print("GATE TEST DONE", flush=True)
