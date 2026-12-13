# 路线3 机制上界测试：用 oracle p（真值算的梯度归属）看"分配"机制有没有余量
# 对照：输入 / 路线1保守 / 路线3(oracle p)
import os
import sys
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\multiscale_coefnet")
import numpy as np
import cv2
from tools import read_img, save_img, calc_psnr, calc_ssim
from stage1_jizhun import laplacian_l0
from assign_sep import assign_separate, oracle_p

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\路线3"
os.makedirs(OUT, exist_ok=True)

names = sorted(os.listdir(BL))
energy = []
for nm in names:
    I = read_img(os.path.join(BL, nm)).astype(np.float64)
    T = read_img(os.path.join(GT, nm)).astype(np.float64)
    energy.append((np.abs(I - T).mean(), nm))
energy.sort(reverse=True)
subs = [("weak", names[:6]), ("strong", [nm for _, nm in energy[:6]])]

for tag, sub in subs:
    a, b = [], []
    for nm in sub:
        I = read_img(os.path.join(BL, nm))
        T = read_img(os.path.join(GT, nm))
        r1, _ = laplacian_l0(I, 0.001, eps_pix=0.1)
        p = oracle_p(I, T)
        r3, R3 = assign_separate(I, p)
        a.append(calc_psnr(r1, T))
        b.append(calc_psnr(r3, T))
        print("%s %s 路线1=%.2f 路线3(oracle p)=%.2f" % (tag, nm, a[-1], b[-1]), flush=True)
        if nm == sub[0]:
            panels = [I, r1, r3, T]
            tags = ["input", "route1", "route3", "gt"]
            small = []
            for q, tg in zip(panels, tags):
                q = cv2.resize(q, (420, 236))
                cv2.putText(q, tg, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                small.append(q)
            save_img(os.path.join(OUT, "oracle_%s_%s" % (tag, nm)), np.hstack(small))
            save_img(os.path.join(OUT, "p_%s.png" % nm), (p * 255).astype(np.uint8))
    print("%s 平均 路线1=%.2f 路线3(oracle)=%.2f  增益=%+.2f" %
          (tag, np.mean(a), np.mean(b), np.mean(b) - np.mean(a)), flush=True)
print("ROUTE3 ORACLE DONE", flush=True)
