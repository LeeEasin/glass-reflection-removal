# 路线2：相对平滑度层分离（Li & Brown, CVPR 2014）的 Python 移植
# 源：src/未交付/li_cvpr14_layer/septRelSmo.m（官方 MATLAB）
# 模型：I = L1 + L2，L1=背景(透射)、L2=反射
#   对 L1 做 l0 式梯度稀疏（弱梯度全归 L2 => L2 自动平滑 = "相对平滑度"）
#   拉普拉斯保真 lambda*||lap(L1)-lap(I)||^2 保住 L1 的细节结构
#   关键差异（相对我们路线1）：L1 被夹在 [0, I] 且逐通道平移归一化 => 色调有物理约束；
#   平滑的加性面纱梯度弱 => 被整层归给 L2 => 从 L1 里连色调一起去掉
# ----------------------------------------------------------------------------
# 模块参数与接口：
#   relsmo(img, lam=50.0, thr=0.05, n_out=3, max_norm_it=80)
#     img          : BGR uint8 输入图
#     lam          : 拉普拉斯保真项权重（越大 L1 越贴近 I 的拉普拉斯结构）
#     thr          : 官方阈值参数；决定每轮 β=2^i/thr 与梯度软阈值 1/β 的尺度
#     n_out        : 外循环轮数（官方默认 3）
#     max_norm_it  : 逐通道平移归一化的最大迭代次数（官方 500，这里 80）
#   返回：(L1 背景/透射层 uint8, L2 反射层 uint8)，L1+L2≈I。
# 频域记号：Dx/Dy 为 x/y 前向差分乘子，F3 为拉普拉斯乘子，Den1=F3²、Den2=|Dx|²+|Dy|²。
# ----------------------------------------------------------------------------
import numpy as np

THR = 0.05          # 官方默认阈值参数
N_OUT = 3           # 官方外循环 3 轮


def grad_x(S):
    return np.concatenate([S[:, 1:, :] - S[:, :-1, :],
                           S[:, 0:1, :] - S[:, -1:, :]], axis=1)


def grad_y(S):
    return np.concatenate([S[1:, :, :] - S[:-1, :, :],
                           S[0:1, :, :] - S[-1:, :, :]], axis=0)


def grad_x_t(G):
    # 和 MATLAB 的 Normin2 第一块逐行对应
    return np.concatenate([G[:, -1:, :] - G[:, 0:1, :],
                           -(G[:, 1:, :] - G[:, :-1, :])], axis=1)


def grad_y_t(G):
    return np.concatenate([G[-1:, :, :] - G[0:1, :, :],
                           -(G[1:, :, :] - G[:-1, :, :])], axis=0)


# Li & Brown 相对平滑度分离：交替做梯度软阈值（把弱梯度整层归给 L2）与频域更新 L1，再把 L1 逐通道平移归一化并夹到 [0,I]；返回 (L1, L2) 两张 uint8。
def relsmo(img, lam=50.0, thr=THR, n_out=N_OUT, max_norm_it=80):
    # img: uint8 BGR；返回 (L1 背景, L2 反射) uint8
    # max_norm_it: 官方为500，此处默认80（探针29）；审计用500对比确认无影响
    I = img.astype(np.float64) / 255.0
    N, M, D = I.shape
    # 频域乘子（循环边界），和 MATLAB psf2otf 等价
    kx = 2 * np.pi * np.fft.rfftfreq(M)[None, :, None]
    ky = 2 * np.pi * np.fft.fftfreq(N)[:, None, None]
    Dx = np.exp(1j * kx) - 1.0
    Dy = np.exp(1j * ky) - 1.0
    F3 = 2 * np.cos(ky) + 2 * np.cos(kx) - 4.0      # 拉普拉斯乘子（符号不影响平方）
    Den1 = (F3 ** 2)                                  # |otfL|^2
    Den2 = np.abs(Dx) ** 2 + np.abs(Dy) ** 2
    FI = np.fft.rfft2(I, axes=(0, 1))
    Normin1 = Den1 * FI

    L1 = I.copy()
    L2 = None
    eps = 1e-16
    for i in range(n_out):
        beta = 2.0 ** i / thr
        den = lam * Den1 + beta * Den2 + eps
        # 更新 g：L1 梯度软阈值（小于 1/beta 的弱梯度置0，它们归 L2）
        gFx = grad_x(L1)
        gFy = grad_y(L1)
        tx = (np.abs(gFx).sum(axis=2) < 1.0 / beta)[:, :, None]
        ty = (np.abs(gFy).sum(axis=2) < 1.0 / beta)[:, :, None]
        gFx = np.where(tx, 0.0, gFx)
        gFy = np.where(ty, 0.0, gFy)
        # 频域解 L1
        Normin2 = grad_x_t(gFx) + grad_y_t(gFy)
        FL1 = (lam * Normin1 + beta * np.fft.rfft2(Normin2, axes=(0, 1))) / den
        L1 = np.fft.irfft2(FL1, s=(N, M), axes=(0, 1))
        # 逐通道平移归一化 + 夹到 [0, I]（官方 normalize 段）
        for c in range(D):
            L1t = L1[:, :, c]
            for _ in range(max_norm_it):
                over = L1t[L1t < 0].sum() + L1t[L1t > I[:, :, c]].sum()
                dt = over * 2 / L1t.size
                L1t = L1t - dt
                if abs(dt) < 1 / L1t.size:
                    break
            L1[:, :, c] = L1t
        L1 = np.clip(L1, 0, I)
        L2 = I - L1
    return ((L1 * 255).astype(np.uint8), (L2 * 255).astype(np.uint8))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, r"D:\数字图像处理大作业\反射去除\src\traditional_methods")   # 复用路线1的读写与指标工具
    from tools import read_img, save_img, calc_psnr
    import os
    BL = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended"
    GT = r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_transmission\transmission_layer"
    OUT = r"D:\数字图像处理大作业\反射去除\结果\路线2相对平滑"
    os.makedirs(OUT, exist_ok=True)
    import cv2
    names = sorted(os.listdir(BL))
    # 强子集6张 + 弱子集6张
    energy = []
    for nm in names:
        I = read_img(os.path.join(BL, nm)).astype(np.float64)
        T = read_img(os.path.join(GT, nm)).astype(np.float64)
        energy.append((np.abs(I - T).mean(), nm))
    energy.sort(reverse=True)
    strong = [nm for _, nm in energy[:6]]
    weak = names[:6]
    for tag, sub in [("weak", weak), ("strong", strong)]:
        ps = []
        for nm in sub:
            I = read_img(os.path.join(BL, nm))
            T = read_img(os.path.join(GT, nm))
            L1, L2 = relsmo(I)
            p = calc_psnr(L1, T)
            ps.append(p)
            print("%s %s 输入=%.2f 路线2=%.2f" % (tag, nm, calc_psnr(I, T), p), flush=True)
            if nm == sub[0]:
                panels = [I, L1, L2, T]
                tags = ["input", "L1_bg", "L2_refl", "gt"]
                small = []
                for q, tg in zip(panels, tags):
                    q = cv2.resize(q, (384, 216))
                    cv2.putText(q, tg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    small.append(q)
                save_img(os.path.join(OUT, "relsmo_%s_%s" % (tag, nm)), np.hstack(small))
        print("%s 平均 路线2=%.2f" % (tag, np.mean(ps)), flush=True)
    print("RELSMO DONE", flush=True)
