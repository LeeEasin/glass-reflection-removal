# 阶段5b：可微的 HQS 展开求解器（torch 版）
# 和 stage1/stage2 的 numpy 版是同一个算法，只有两点不同：
#   1) 硬阈值换成软阈值 sigmoid（硬阈值梯度处处为0，没法端到端训练）
#   2) 全部用 torch 写，FFT/roll 都可微，loss 能一路传回参数网络
# beta 日程：原算法 2*lam 起、每轮翻倍到 1e5（约25轮）；
#   展开只留 K 步，把 beta 按等比插值铺满同一区间（首尾和原算法一致）
import torch
import numpy as np


def grad_x(S):
    return torch.cat([S[:, :, :, 1:] - S[:, :, :, :-1],
                      S[:, :, :, 0:1] - S[:, :, :, -1:]], dim=3)


def grad_y(S):
    return torch.cat([S[:, :, 1:, :] - S[:, :, :-1, :],
                      S[:, :, 0:1, :] - S[:, :, -1:, :]], dim=2)


class UnrolledHQS(torch.nn.Module):
    def __init__(self, K=4, lam0=0.001, betamax=1e5, eps_pix=0.1, sharp=10.0):
        super().__init__()
        self.K = K
        self.eps = eps_pix
        self.sharp = sharp
        # beta 等比铺满 [2*lam0, betamax]
        b0 = 2 * lam0
        self.betas = [b0 * (betamax / b0) ** (t / max(K - 1, 1)) for t in range(K)]
        self.cache = {}

    def _freq(self, H, W, device):
        key = (H, W, str(device))
        if key not in self.cache:
            ky = 2 * np.pi * torch.fft.fftfreq(H, device=device)[:, None]
            kx = 2 * np.pi * torch.fft.rfftfreq(W, device=device)[None, :]
            F3 = 2 * torch.cos(ky) + 2 * torch.cos(kx) - 4.0
            Dx = torch.exp(1j * kx) - 1.0
            Dy = torch.exp(1j * ky) - 1.0
            self.cache[key] = (F3, Dx, Dy)
        return self.cache[key]

    def solve_T(self, I, H, V, beta):
        # 频域闭式解（和 numpy 版同公式），FFT 可微
        B, C, Hh, Ww = I.shape
        F3, Dx, Dy = self._freq(Hh, Ww, I.device)
        F3 = F3[None, None]; Dx = Dx[None, None]; Dy = Dy[None, None]
        den = F3 * F3 + beta * (Dx.abs() ** 2 + Dy.abs() ** 2) + self.eps
        den = den.clone()
        den[:, :, 0, 0] = 1.0                    # DC 单独补，防 0/0
        FI = torch.fft.rfft2(I)
        FH = torch.fft.rfft2(H)
        FV = torch.fft.rfft2(V)
        num = F3 * F3 * FI + beta * (Dx.conj() * FH + Dy.conj() * FV) + self.eps * FI
        FT = num / den
        FT[:, :, 0, 0] = FI[:, :, 0, 0]
        return torch.fft.irfft2(FT, s=(Hh, Ww))

    def forward(self, I, lam_map):
        # I: (B,3,H,W) 0~1；lam_map: (B,1,H,W) 逐像素 lambda（由参数网络给出）
        S = I
        mids = []                                # 存每步中间图，Demo 可视化用
        for beta in self.betas:
            hx = grad_x(S)
            hy = grad_y(S)
            mag = (hx ** 2 + hy ** 2).sum(dim=1, keepdim=True)
            thresh = lam_map / beta
            # 软阈值：mag/thresh 是无量纲比值，sigmoid 斜率固定即可
            mask = torch.sigmoid((mag / (thresh + 1e-12) - 1.0) * self.sharp)
            H = hx * mask
            V = hy * mask
            S = self.solve_T(I, H, V, beta)
            mids.append(S)
        return S.clamp(0, 1), mids
