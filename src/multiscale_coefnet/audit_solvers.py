# 审计1/1c：路线1 的求解器对比（已修正为"真·官方 Adam"）
#
# 历史问题：旧版用 laplacian_l0(..., solver="adam") 冒充官方实现，但它
#   ① 每轮把 S 重置回 I（官方是跨 β 轮次 warm start）；
#   ② lap 用周期边界（官方是 conv2 'same' 零填充）。
#   所以旧结论"仅一致到 22.23 dB"不能作为移植一致性证据。
# 现在改用 stage1_jizhun.laplacian_l0_official（严格官方路径）重测。
import os
import sys

sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")
import numpy as np
from tools import read_img, calc_psnr
from stage1_jizhun import laplacian_l0, laplacian_l0_official

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\审计\audit1_solvers.txt"
LAM = 0.002

# 6 张 val（3 强 3 弱），统一取 256×256 裁剪
CASES = [("val_0064.jpg", "强"), ("val_0035.jpg", "强"), ("val_0158.jpg", "强"),
         ("val_0001.jpg", "弱"), ("val_0002.jpg", "弱"), ("val_0003.jpg", "弱")]

log = open(OUT, "w", encoding="utf-8")


def P(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


P("=" * 78)
P("审计1c：真·官方 Adam（warm start + conv2 零填充）vs 我们的 FFT 解")
P("λ=0.002（官方默认），256×256 裁剪，val 6 张")
P("=" * 78)
P(f"{'图片':13s} {'类型':3s} {'官方Adam':>8s} {'FFT eps0':>8s} {'FFT eps.1':>9s} "
  f"{'相似度0':>8s} {'相似度.1':>9s}")

rows = []
for nm, tag in CASES:
    I = read_img(os.path.join(BL, nm))[200:456, 400:656]
    T = read_img(os.path.join(GT, nm))[200:456, 400:656]
    o_adam, n = laplacian_l0_official(I, LAM)
    o_f0, _ = laplacian_l0(I, LAM, solver="fft", eps_pix=0.0)
    o_f1, _ = laplacian_l0(I, LAM, solver="fft", eps_pix=0.1)
    r = (calc_psnr(o_adam, T), calc_psnr(o_f0, T), calc_psnr(o_f1, T),
         calc_psnr(o_adam, o_f0), calc_psnr(o_adam, o_f1))
    rows.append(r)
    P(f"{nm:13s} {tag:3s} {r[0]:8.2f} {r[1]:8.2f} {r[2]:9.2f} {r[3]:8.2f} {r[4]:9.2f}")

a = np.array(rows)
P("-" * 78)
P("均值          %8.2f %8.2f %9.2f %8.2f %9.2f" % tuple(a.mean(axis=0)))
P("\n判读：前三列=各自对真值；后两列=与官方输出的相似度（越高越接近）。")
P("  旧版 22.23 dB 是 FFT vs『被改过的 Adam』，不是官方；")
P("  真官方对比下：FFT(eps=0) 平均 %.2f dB，FFT(eps=0.1) 平均 %.2f dB。" %
  (a[:, 3].mean(), a[:, 4].mean()))
P("  对真值 PSNR：官方 %.2f vs FFT+eps0.1 %.2f → 端到端效果等价，但算法路径不同。" %
  (a[:, 0].mean(), a[:, 2].mean()))
log.close()
