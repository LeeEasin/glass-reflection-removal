# 阶段5b：学习参数图 vs 解析 λ(M) 对比（弱/强子集），结果只写 结果/阶段5b（不动已有结果）
# 另含暖启动一致性检查：未训练的网络输出应与解析管线接近（验证展开实现正确）
import os
import sys
import numpy as np
import cv2
import torch
from tools import read_img, save_img, calc_psnr, calc_ssim
from stage2_zishiying import make_M, laplacian_l0_zishiying
from stage3_xiufu import xiufu
from stage5b_model import ParamNet, sobel_E
from stage5b_unroll import UnrolledHQS

BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
OUT = r"D:\数字图像处理大作业\反射去除\结果\阶段5b"
os.makedirs(OUT, exist_ok=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hqs = UnrolledHQS(K=4).to(dev)


def run_learned(I, net):
    # 全分辨率跑学习参数图管线（GPU），后处理仍用传统 xiufu
    M = make_M(I)
    It = torch.from_numpy(I.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    Mt = torch.from_numpy(M.astype(np.float32))[None, None].to(dev)
    with torch.no_grad():
        lam = net(It, Mt, sobel_E(It))
        out, mids = hqs(It, lam)
    s2 = (out[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    s3 = xiufu(s2, M)
    return s2, s3, mids


def run_analytic(I):
    M = make_M(I)
    s2, _ = laplacian_l0_zishiying(I, 0.001, M, 1.0, eps_pix=0.1, gate=0.05)
    s3 = xiufu(s2, M)
    return s2, s3


def subset(names_all, strong=False):
    if not strong:
        return names_all[:6]
    energy = []
    for nm in names_all:
        I = read_img(os.path.join(BL, nm)).astype(np.float64)
        T = read_img(os.path.join(GT, nm)).astype(np.float64)
        energy.append((np.abs(I - T).mean(), nm))
    energy.sort(reverse=True)
    return [nm for _, nm in energy[:6]]


def main():
    names = sorted(os.listdir(BL))
    warm = ParamNet().to(dev)          # 未训练=暖启动=解析配置
    trained = ParamNet().to(dev)
    trained.load_state_dict(torch.load(
        r"D:\数字图像处理大作业\反射去除\src\traditional_methods\weights\nnB_last.pth",
        map_location=dev, weights_only=True))
    warm.eval(); trained.eval()

    # 暖启动一致性：val_0001 上 暖启动展开版 vs 解析numpy版
    I = read_img(os.path.join(BL, names[0]))
    T = read_img(os.path.join(GT, names[0]))
    _, s3a = run_analytic(I)
    _, s3w, _ = run_learned(I, warm)
    print("暖启动一致性: 解析=%.2f 暖启动展开=%.2f （应接近）" %
          (calc_psnr(s3a, T), calc_psnr(s3w, T)), flush=True)

    for tag, strong in [("weak", False), ("strong", True)]:
        sub = subset(names, strong)
        rows = []
        for nm in sub:
            I = read_img(os.path.join(BL, nm))
            T = read_img(os.path.join(GT, nm))
            _, s3a = run_analytic(I)
            _, s3l, mids = run_learned(I, trained)
            pin = calc_psnr(I, T)
            pa, pl = calc_psnr(s3a, T), calc_psnr(s3l, T)
            sa, sl = calc_ssim(s3a, T), calc_ssim(s3l, T)
            rows.append([pin, pa, pl, sa, sl])
            print("%s %s 输入=%.2f 解析=%.2f 学习=%.2f (SSIM %.4f/%.4f)" %
                  (tag, nm, pin, pa, pl, sa, sl), flush=True)
            if nm == sub[0]:
                panels = [I, s3a, s3l, T]
                tags = ["input", "analytic", "learned", "gt"]
                small = []
                for q, tg in zip(panels, tags):
                    q = cv2.resize(q, (384, 216))
                    cv2.putText(q, tg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    small.append(q)
                save_img(os.path.join(OUT, "duibi_%s_%s" % (tag, nm)), np.hstack(small))
                # 展开中间步可视化（Demo素材）：K步的中间图
                ms = []
                for k, mid in enumerate(mids):
                    q = (mid[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                    q = cv2.resize(q, (300, 169))
                    cv2.putText(q, "step%d" % (k + 1), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    ms.append(q)
                save_img(os.path.join(OUT, "unroll_steps_%s.jpg" % nm), np.hstack(ms))
        a = np.array(rows)
        print("%s 平均 输入=%.2f 解析=%.2f 学习=%.2f | SSIM 解析=%.4f 学习=%.4f" %
              (tag, a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), a[:, 4].mean()), flush=True)
    print("STAGE5B COMPARE DONE", flush=True)


if __name__ == "__main__":
    main()
