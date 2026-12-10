# 阶段5：NN-A 迷你 U-Net，约0.3M参数
# 输入 I（3通道），输出反光地图 M（1通道，0~1）
# 结构就是最朴素的 U-Net：三层下采样 + 三层上采样 + 跳连，初学者能逐行讲
import torch
import torch.nn as nn


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class MiniUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = conv_block(3, 16)
        self.down2 = conv_block(16, 32)
        self.down3 = conv_block(32, 64)
        self.bottleneck = conv_block(64, 64)
        self.up3 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.up3b = conv_block(96, 32)      # 32(上采样) + 64(d3跳连) = 96
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.up2b = conv_block(48, 16)      # 16(上采样) + 32(d2跳连) = 48
        self.up1 = nn.ConvTranspose2d(16, 16, 2, stride=2)
        self.up1b = conv_block(32, 16)      # 16(上采样) + 16(d1跳连) = 32
        self.head = nn.Conv2d(16, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        b = self.bottleneck(self.pool(d3))
        u3 = self.up3b(torch.cat([self.up3(b), d3], dim=1))
        u2 = self.up2b(torch.cat([self.up2(u3), d2], dim=1))
        u1 = self.up1b(torch.cat([self.up1(u2), d1], dim=1))
        return torch.sigmoid(self.head(u1))


if __name__ == "__main__":
    m = MiniUNet()
    n = sum(p.numel() for p in m.parameters())
    print("参数量:", n)
    y = m(torch.randn(1, 3, 256, 256))
    print("输出形状:", tuple(y.shape))
