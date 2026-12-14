# 路线2 更正版：加逐通道仿射对齐（探针38），与交付路线1 同表（弱6+强6）
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods\li_brown_fusion")
import numpy as np
from tools import read_img, calc_psnr
from relsmo import relsmo
from pipeline_entry import process

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"


def affine(L1, I):
    Lf = L1.astype(np.float64)
    out = Lf.copy()
    for ch in range(3):
        mi, si = I[:, :, ch].mean(), I[:, :, ch].std() + 1e-6
        ml, sl = Lf[:, :, ch].mean(), Lf[:, :, ch].std() + 1e-6
        out[:, :, ch] = (Lf[:, :, ch] - ml) * (si / sl) + mi
    return np.clip(out, 0, 255).astype(np.uint8)


names = sorted(os.listdir(BL))
en = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float64)
    T = read_img(os.path.join(GT, nm)).astype(np.float64)
    en.append((np.abs(I - T).mean(), nm))
en.sort(reverse=True)
for tag, sub in [("weak", names[:6]), ("strong", [n for _, n in en[:6]])]:
    r = {"in": [], "r1": [], "r2raw": [], "r2fix": []}
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        R1 = process(I, 0.0)["restored"]
        L1, _ = relsmo(I, 50.0, 0.05)
        L1f = affine(L1, I)
        r["in"].append(calc_psnr(I, T)); r["r1"].append(calc_psnr(R1, T))
        r["r2raw"].append(calc_psnr(L1, T)); r["r2fix"].append(calc_psnr(L1f, T))
        print("%s %s 输入=%.2f 路线1=%.2f 路线2raw=%.2f 路线2对齐=%.2f" %
              (tag, nm, r["in"][-1], r["r1"][-1], r["r2raw"][-1], r["r2fix"][-1]), flush=True)
    m = {k: np.mean(v) for k, v in r.items()}
    print(">>> %s 平均 输入=%.2f 路线1=%.2f 路线2raw=%.2f 路线2对齐=%.2f" %
          (tag, m["in"], m["r1"], m["r2raw"], m["r2fix"]), flush=True)
print("R2 FIXED DONE", flush=True)
