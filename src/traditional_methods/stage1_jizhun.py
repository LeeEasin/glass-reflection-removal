# 阶段1：基于 Arvanitopoulos CVPR2017 官方 MATLAB（Laplacian_l0.m）的 Python 重实现
# 注意口径：公式、阈值、β 调度、Adam 超参与官方一致；但求解器换成 FFT 闭式解、
#   拉普拉斯用周期边界（官方是零填充 conv2）、并额外加了 eps_pix 像素保真项，
#   因此不能称为"官方逐行移植"。真正的官方路径见 lap_zero / laplacian_l0_official。
# 论文要解的问题：min ||L(T)-L(Y)||^2 + lambda * C(T)
#   L 是拉普拉斯算子，C(T) 是梯度的 l0 计数（数有多少个像素梯度不为0）
# 解法叫半二次分裂：引入辅助变量 (H,V) 近似梯度，然后两步轮流做
#   第1步 (H,V)：闭式阈值收缩（论文式12）
#   第2步 T：用 Adam 梯度下降走固定步数（论文式9、10）
# ----------------------------------------------------------------------------
# 接口与参数：
#   输入：img 为 BGR uint8（H×W×3，也可传灰度）；lam 为 L0 梯度稀疏权重 λ，
#         越大越平滑（会把更多弱梯度当“反光/噪声”擦掉）。
#   输出：laplacian_l0 返回 (复原图 uint8, 外循环轮数 n_out)；n_out 由 β 增长次数决定。
#   参数：β 从 2λ 起每轮乘 KAPPA(2) 直到 BETAMAX(1e5)；每轮内层用 100 步 Adam(α=0.001)。
#   两个 T 子问题求解器：
#     - solve_T_fft   频域闭式解（默认，快约百倍，带 eps_pix 像素保真项防色调漂移）；
#     - solve_T       原始 Adam 迭代版（慢，仅供对照与审计）。
#   调用关系：stage2_zishiying 复用其差分/拉普拉斯算子与求解器；stage4_fengge
#             的 make_Mprime 会调 laplacian_l0 得到全局版结果做分歧图。
# ----------------------------------------------------------------------------
import cv2
import numpy as np
from tools import read_img, save_img, calc_psnr, calc_ssim

# ------- 参数，和官方 MATLAB 默认值保持一致 -------
KAPPA = 2.0        # beta 每轮翻几倍
BETAMAX = 1e5      # beta 的上限，到了就停
ADAM_IT = 100      # 每轮外循环里 Adam 走多少步
ALPHA = 0.001      # Adam 学习率
B1 = 0.9           # Adam 的一阶矩系数
B2 = 0.999         # Adam 的二阶矩系数
EPS = 1e-8

# 拉普拉斯卷积核，论文式(5)
KERNEL_LAP = np.array([[0, 1, 0],
                       [1, -4, 1],
                       [0, 1, 0]], np.float64)


# x 方向前向差分算子（循环边界）：S[:,1:]-S[:,:-1]，末列绕回第 0 列，对应 MATLAB diff+wrap。
def grad_x(S):
    # x 方向前向差分，边界用循环接法（和 MATLAB 的 diff+wrap 一样）
    return np.concatenate([S[:, 1:, :] - S[:, :-1, :],
                           S[:, 0:1, :] - S[:, -1:, :]], axis=1)


# y 方向前向差分算子（循环边界）：与 grad_x 对称，沿行方向。
def grad_y(S):
    # y 方向前向差分，同样循环边界
    return np.concatenate([S[1:, :, :] - S[:-1, :, :],
                           S[0:1, :, :] - S[-1:, :, :]], axis=0)


# grad_x 的伴随（转置）算子，梯度回传/正规方程用，对应 MATLAB 的 nabla_t。
def grad_x_t(G):
    # 差分算子的转置（伴随），对应 MATLAB 里 nabla_t 那两行
    return np.concatenate([G[:, -1:, :] - G[:, 0:1, :],
                           -(G[:, 1:, :] - G[:, :-1, :])], axis=1)


# grad_y 的伴随（转置）算子。
def grad_y_t(G):
    return np.concatenate([G[-1:, :, :] - G[0:1, :, :],
                           -(G[1:, :, :] - G[:-1, :, :])], axis=0)


# 周期边界拉普拉斯：上下左右四邻居之和减去 4 倍自身（roll 实现 BORDER_WRAP）。
def lap(S):
    # 循环边界的拉普拉斯：上下左右四个移位相加再减4倍自己
    # 注意：这是周期卷积，和官方 MATLAB 的 conv2(f3,'same')（零填充）不一样，
    #       两者在图像边界处解不同的离散目标；此处保留周期版是因为 FFT 闭式解要求周期。
    # 注：cv2.filter2D 默认不支持 BORDER_WRAP，会直接报错，所以用 roll 写
    return (np.roll(S, -1, axis=0) + np.roll(S, 1, axis=0) +
            np.roll(S, -1, axis=1) + np.roll(S, 1, axis=1) - 4 * S)


def lap_zero(S):
    # 官方 MATLAB 的拉普拉斯：conv2(S, f3, 'same')，即零填充边界（灰度/彩色都支持）
    if S.ndim == 2:
        return cv2.filter2D(S, -1, KERNEL_LAP, borderType=cv2.BORDER_CONSTANT)
    return np.stack([cv2.filter2D(S[:, :, c], -1, KERNEL_LAP,
                                  borderType=cv2.BORDER_CONSTANT)
                     for c in range(S.shape[2])], axis=2)


def laplacian_l0_official(img, lam, kappa=KAPPA):
    """严格按官方 Laplacian_l0.m 的求解路径实现（仅用于移植一致性审计）：
       - S 跨外层 beta 轮次延续（warm start），不重置；
       - 拉普拉斯用 conv2 'same' 零填充；差分仍用 diff+wrap；
       - 无 eps_pix 像素保真项；
       - 支持灰度与彩色（官方 D==1 / D==3）。
    交付用的 laplacian_l0 走 FFT + eps_pix，是另一个算法，不能拿来当官方对齐证据。
    """
    A = img.astype(np.float64) / 255.0
    gray_in = (A.ndim == 2)          # 灰度图先升成单通道，出口再降回，复用同一套差分算子
    if gray_in:
        A = A[:, :, None]
    S = A.copy()
    I = A.copy()
    IL = lap_zero(I)
    ILT = lap_zero(IL)
    beta = 2 * lam
    n_out = 0
    while beta < BETAMAX:
        n_out += 1
        hx = grad_x(S)
        hy = grad_y(S)
        if S.ndim == 3:      # 彩色：按通道求和
            mag = (hx ** 2 + hy ** 2).sum(axis=2)[:, :, None]
        else:                # 灰度：官方 D==1 分支
            mag = hx ** 2 + hy ** 2
        small = mag < lam / beta
        H = np.where(small, 0.0, hx)
        V = np.where(small, 0.0, hy)
        mt = np.zeros_like(S)
        vt = np.zeros_like(S)
        for t in range(1, ADAM_IT + 1):
            SL = lap_zero(S)
            SLT = lap_zero(SL)
            g = 2 * (SLT - ILT) + 2 * beta * (grad_x_t(grad_x(S) - H) +
                                              grad_y_t(grad_y(S) - V))
            mt = B1 * mt + (1 - B1) * g
            vt = B2 * vt + (1 - B2) * g * g
            mh = mt / (1 - B1 ** t)
            vh = vt / (1 - B2 ** t)
            S = S - ALPHA * mh / (np.sqrt(vh) + EPS)
        beta = beta * kappa
    S = np.clip(S, 0, 1)
    if gray_in:
        S = S[:, :, 0]
    return (S * 255).astype(np.uint8), n_out


# Adam 求解 T 子问题：每步算梯度 g=2Lᵀ(LT-LY)+2β∇ᵀ(∇T-G)，再做偏差校正后的 Adam 更新；返回 T（float 0~1）。
def solve_T(I, H, V, beta, adam_it=ADAM_IT):
    # T 子问题：梯度 = 2*L^T(L(T)-L(Y)) + 2*beta*grad^T(grad T - G)，论文式(10)
    # 和 MATLAB 一样，I 的拉普拉斯只算一次，循环里只算 S 的
    # 注意：这里每轮都从 S=I 重新起跑，且 lap 是周期边界，所以它与官方 Adam 并非同一算法；
    #       官方是 S 跨 beta 轮次延续 + 零填充 conv2（见 laplacian_l0_official）。
    S = I.copy()
    IL = lap(I)
    ILT = lap(IL)
    mt = np.zeros_like(S)   # Adam 的一阶矩
    vt = np.zeros_like(S)   # Adam 的二阶矩
    for t in range(1, adam_it + 1):
        hx = grad_x(S)
        hy = grad_y(S)
        SL = lap(S)
        SLT = lap(SL)
        g = 2 * (SLT - ILT) + 2 * beta * (grad_x_t(hx - H) + grad_y_t(hy - V))
        mt = B1 * mt + (1 - B1) * g
        vt = B2 * vt + (1 - B2) * g * g
        mh = mt / (1 - B1 ** t)
        vh = vt / (1 - B2 ** t)
        S = S - ALPHA * mh / (np.sqrt(vh) + EPS)
    return S


# FFT 闭式求解 T 子问题：频域逐点除法替代 100 步 Adam；eps_pix>0 时加入 ‖T-I‖² 保真项压住平坦区色调漂移。返回 float 图（0~1）。
def solve_T_fft(I, H, V, beta, eps_pix=0.0):
    # T 子问题的频域闭式解：把 100 步 Adam 换成一次 FFT 求解，快约一百倍
    # 推导：循环边界下 拉普拉斯/差分 在傅里叶域都是逐点乘子，正规方程可以直接除
    # 坑1：分母在直流(DC)处为0（常数项不定，就是论文3.1节说的全局平移问题），
    #      这里把结果的 DC 直接设成 I 的 DC，也就是逐通道均值对齐输入，作为补偿
    # 坑2：拉普拉斯保真不管低频，精确解会让大片平坦区色调漂（实测 PSNR 暴跌），
    #      加一项 eps_pix*||T-I||^2 像素保真压住漂移（Heydecker TIP2019 就是 L2+拉普拉斯组合）
    Hh, Ww = I.shape[0], I.shape[1]
    key = (Hh, Ww)
    if key not in solve_T_fft.cache:
        ky = 2 * np.pi * np.fft.fftfreq(Hh)[:, None, None]   # 行方向频率
        kx = 2 * np.pi * np.fft.rfftfreq(Ww)[None, :, None]  # 列方向频率
        F3 = 2 * np.cos(ky) + 2 * np.cos(kx) - 4.0           # 拉普拉斯核的乘子（实数）
        Dx = np.exp(1j * kx) - 1.0                           # 列方向前向差分的乘子
        Dy = np.exp(1j * ky) - 1.0                           # 行方向前向差分的乘子
        solve_T_fft.cache[key] = (F3, Dx, Dy)
    F3, Dx, Dy = solve_T_fft.cache[key]
    den = F3 * F3 + beta * (np.abs(Dx) ** 2 + np.abs(Dy) ** 2) + eps_pix
    den[0, 0, :] = 1.0             # 防 0/0 警告，DC 后面单独补
    FI = np.fft.rfft2(I, axes=(0, 1))
    FH = np.fft.rfft2(H, axes=(0, 1))
    FV = np.fft.rfft2(V, axes=(0, 1))
    num = F3 * F3 * FI + beta * (np.conj(Dx) * FH + np.conj(Dy) * FV) + eps_pix * FI
    FT = num / den
    FT[0, 0, :] = FI[0, 0, :]      # DC 补偿：均值对齐输入
    S = np.fft.irfft2(FT, s=(Hh, Ww), axes=(0, 1))
    return S


solve_T_fft.cache = {}


# Laplacian L0 主入口：半二次分裂交替求 (H,V) 闭式阈值与 T 子问题，β 递增到 BETAMAX 后返回 (uint8 结果, 轮数)。
def laplacian_l0(img, lam, solver="fft", eps_pix=0.0):
    # 主函数，对应 MATLAB 的 Laplacian_l0(Im, lambda, kappa)
    S = img.astype(np.float64) / 255.0
    I = S.copy()
    beta = 2 * lam          # beta 初值，官方代码就是 2*lambda
    n_out = 0
    while beta < BETAMAX:
        n_out += 1
        # 第1步：(H,V) 子问题，闭式阈值，论文式(12)
        hx = grad_x(S)
        hy = grad_y(S)
        mag = (hx ** 2 + hy ** 2).sum(axis=2)      # 三个通道的梯度平方和
        mask = (mag < lam / beta)[:, :, None]      # True 表示梯度太小，直接置0
        H = np.where(mask, 0.0, hx)
        V = np.where(mask, 0.0, hy)
        # 第2步：T 子问题（fft 闭式解为主，adam 留作交叉验证）
        if solver == "fft":
            S = solve_T_fft(I, H, V, beta, eps_pix)
        else:
            S = solve_T(I, H, V, beta)
        beta = beta * KAPPA
    S = np.clip(S, 0, 1)
    return (S * 255).astype(np.uint8), n_out


if __name__ == "__main__":
    # 单独跑一下看看：拿第一张验证图试
    img = read_img(r"D:\数字图像处理大作业\反射去除\数据集\OpenRR-5k\extracted\val_300_blended\val_300\blended\val_0001.jpg")
    out, n = laplacian_l0(img, 0.002)
    print("外循环轮数:", n)
    save_img(r"D:\数字图像处理大作业\反射去除\结果\阶段1_3\stage1_demo.png", out)
    print("done")
