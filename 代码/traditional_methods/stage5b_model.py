# 阶段5b：参数网络——输入 (I, 手工M)，输出逐像素的 lambda 调整图和保护图
# 暖启动是核心设计（探针14教训：不能指望小网络从零学会）：
#   最后一层卷积权重全0、偏置设成固定值，使初始输出恰好等于调好的解析配置
#   lambda_map = lam0*(gate+beta*M) * exp(0.3*a)，a初始=0 → 乘子=1（就是解析版）
#   保护系数 = 0.7*sigmoid(p)，p初始=0.85 → ≈0.49... 不对，要=0.7 → p=logit(1)=0? 
#   简化：保护强度 g = sigmoid(p)，p初始=0.847 → g≈0.7，正好等于解析版的0.7
# 训练只是在这个已知好点上做逐像素微调，不会从零崩掉
import torch
import torch.nn as nn
import numpy as np


class ParamNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 4层小卷积，约5万参数，输入4通道(I三通道+M一通道)
        self.body = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(24, 2, 3, padding=1)   # 通道0=a(lambda调整)，通道1=p(保护)
        # 暖启动：权重0、偏置 [0, 0.847]
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias[0] = 0.0
            self.head.bias[1] = float(np.log(0.7 / 0.3))   # sigmoid(0.847)=0.7

    def forward(self, I, M, E):
        # E 是边缘强度图（Sobel幅值，固定不训练），保护只作用在强边缘处
        x = torch.cat([I, M], dim=1)
        o = self.head(self.body(x))
        a = o[:, 0:1]
        g = torch.sigmoid(o[:, 1:2])
        lam_map = 0.001 * (0.05 + 1.0 * M) * torch.exp(0.3 * a)   # 解析式×学习乘子
        lam_map = lam_map * (1.0 - g * E)                          # 边缘保护
        return lam_map


def sobel_E(I):
    # I: (B,3,H,W) 0~1 torch；输出归一化边缘幅值 (B,1,H,W)，不参与训练
    with torch.no_grad():
        g = I.mean(dim=1, keepdim=True)
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          dtype=I.dtype, device=I.device)[None, None] / 8.0
        gx = torch.nn.functional.conv2d(g, kx, padding=1)
        gy = torch.nn.functional.conv2d(g, kx.transpose(2, 3), padding=1)
        e = torch.sqrt(gx * gx + gy * gy)
        e = e / (e.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return e


if __name__ == "__main__":
    from stage5b_unroll import UnrolledHQS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = ParamNet().to(dev)
    hqs = UnrolledHQS(K=4).to(dev)
    I = torch.rand(2, 3, 256, 256, device=dev)
    M = torch.rand(2, 1, 256, 256, device=dev)
    E = sobel_E(I)
    lam = net(I, M, E)
    out, mids = hqs(I, lam)
    # 注意：不能用 out.mean() 当测试损失——均值=DC分量，而DC被强制对齐输入，
    # 不经过网络，梯度天然为0。用 L1 对随机目标验证真实梯度通路
    target = torch.rand_like(out)
    loss = (out - target).abs().mean()
    loss.backward()   # 验证梯度能传回网络
    gnorm = sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
    print("参数量:", sum(p.numel() for p in net.parameters()),
          "| 输出:", tuple(out.shape), "| 中间步:", len(mids), "| 梯度和:", round(gnorm, 6))
