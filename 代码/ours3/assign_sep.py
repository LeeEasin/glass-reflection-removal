# 路线3：受 Levin & Weiss TPAMI 2007 启发的"软梯度收缩"（本项目仅报告 oracle 上界）
#
# 重要口径说明：这不是 L&W 的实现，也不是它的"自动化版"。L&W 原模型是
#   5 个导数滤波器（Gx/Gy/Gxx/Gxy/Gyy）+ 混合拉普拉斯稀疏先验 + EM/IRLS +
#   用户稀疏笔触标注；本项目只是一个一阶、二次能量、稠密 p 的简化版本。
#   真实数据上的 p 由 oracle_p 用真值计算，属于机制上界，不是可用算法；
#   全项目没有从 I 估计 p 的可用模块。
#
# 与路线1/2 的根本区别（立项理由）：
#   路线1(l0抑制)、路线2(相对平滑度) 都是"平滑"——把弱梯度抹平，连带抹掉背景纹理
#   路线3 是"分配"——把每个梯度判给 T 或 R，T 该有的纹理一个不丢
#
# 目标函数（对 T 求最小，R = I - T 硬约束）：
#   E(T) = Σ_p [ (1-p)|∇T - ∇I|² + p|∇T|² + ε|T-I|² ]
#   p=0(背景边缘)：T 必须保留该处梯度 -> 纹理保真
#   p=1(反射边缘)：T 该处应无梯度   -> 反射被推给 R
# 一阶条件：(-Δ + ε)T = div((1-p)∇I) + εI
# 常系数 + 周期边界 => 一次 FFT 精确求解（无迭代、无收敛问题）
import numpy as np


def grad_x(S):
    return np.concatenate([S[:, 1:, :] - S[:, :-1, :],
                           S[:, 0:1, :] - S[:, -1:, :]], axis=1)


def grad_y(S):
    return np.concatenate([S[1:, :, :] - S[:-1, :, :],
                           S[0:1, :, :] - S[-1:, :, :]], axis=0)


def div_t(gx, gy):
    # 前向差分的负伴随（散度），与 grad_* 配对，保证能量正定
    dx = np.concatenate([gx[:, -1:, :] - gx[:, 0:1, :],
                         -(gx[:, 1:, :] - gx[:, :-1, :])], axis=1)
    dy = np.concatenate([gy[-1:, :, :] - gy[0:1, :, :],
                         -(gy[1:, :, :] - gy[:-1, :, :])], axis=0)
    return dx + dy


def assign_separate(I_u8, p, eps=0.01):
    # I_u8: uint8 BGR；p: (H,W) 或 (H,W,1) 反射梯度概率 ∈[0,1]
    # 返回 (T 复原图, R 反射层) uint8
    I = I_u8.astype(np.float64) / 255.0
    if p.ndim == 2:
        p = p[:, :, None]
    H, W, _ = I.shape
    # 右侧：推导 (-Δ+ε)T = grad^T((1-p)∇I) + εI
    #   grad^T = 负散度（div_t）；探针34：初版误写 -div_t，符号反了导致结果崩坏
    q = 1.0 - p
    gx = grad_x(I) * q
    gy = grad_y(I) * q
    b = div_t(gx, gy) + eps * I
    # 左侧符号：(-Δ + ε)，周期边界下 -Δ 的频域乘子 = |Dx|² + |Dy|²
    kx = 2 * np.pi * np.fft.rfftfreq(W)[None, :, None]
    ky = 2 * np.pi * np.fft.fftfreq(H)[:, None, None]
    sym = np.abs(np.exp(1j * kx) - 1.0) ** 2 + np.abs(np.exp(1j * ky) - 1.0) ** 2
    den = sym + eps
    FT = np.fft.rfft2(b, axes=(0, 1)) / den
    T = np.fft.irfft2(FT, s=(H, W), axes=(0, 1))
    T = np.clip(T, 0, 1)
    R = np.clip(I - T, 0, 1)
    return (T * 255).astype(np.uint8), (R * 255).astype(np.uint8)


def oracle_p(I_u8, T_true_u8, smooth=1.0, delta=1e-4):
    # oracle 概率（需要真值，只用于估计机制上界，不能实际推理）：
    #   该处梯度更像 R 还是 T；p 越高表示越应把梯度判给反射层
    I = I_u8.astype(np.float64) / 255.0
    Tt = T_true_u8.astype(np.float64) / 255.0
    R = I - Tt
    def energy(S):
        return (grad_x(S) ** 2 + grad_y(S) ** 2).mean(axis=2)
    eT, eR = energy(Tt), energy(R)
    p = eR / (eR + eT + delta)
    if smooth > 0:
        import cv2
        p = cv2.GaussianBlur(p, (0, 0), smooth)
    return np.clip(p, 0, 1)
