"""
低分辨率学生网络（v2）：部署在 1/4 分辨率（272x480），残差由 RGA 硬件上采样。

为什么这么改（2026-11-24 板端实测）：
    RK3576 NPU 上同一结构，1088x1920 要 87ms、544x960 要 46.5ms、272x480 只要 13.9ms，
    基本按像素数线性。30fps 只有 33ms 预算，全分辨率根本做不到。
    水下去雾/色彩恢复本质是低频量，在 1/4 分辨率上做，再把残差双线性放大 4 倍
    叠加回原图，视觉上几乎无差（高频细节本来也没被增强）。

相对 v1 的三处结构性改动：
 1. **GroupNorm → BatchNorm**。GN 每层要在 H×W 上做全局归约，NPU 上极慢：
    v1 实测 1476ms/帧，去掉 GN 同结构只要 87ms（31 倍）。BN 在导出时能折进卷积，
    运行时零成本。
 2. 输入输出都在 272x480，不做模型内上采样（Resize 在 NPU 上也不便宜）。
 3. 残差零初始化的层**只保留最后一层**（v1 因为 head/refine 双零初始化，
    梯度互相乘成 0，模型完全学不动）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


def ds_conv(cin, cout, stride=1):
    """深度可分离 + BN"""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.SiLU(inplace=True),
        nn.Conv2d(cin, cout, 1, 1, 0, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(inplace=True),
    )


class FiLM(nn.Module):
    """全局条件：GAP → MLP → 每通道 scale/shift（GAP 在 1/16 分辨率上，代价可忽略）"""

    def __init__(self, ch, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(ch, hidden), nn.SiLU(inplace=True), nn.Linear(hidden, ch * 2)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        g = self.mlp(x.mean(dim=(2, 3)))
        s, b = g.chunk(2, dim=1)
        return x * (1 + s[..., None, None]) + b[..., None, None]


class StudentLowRes(nn.Module):
    """输入 1x3x272x480（0~1），输出同尺寸残差；应用侧做 4x 上采样后与原图相加。"""

    def __init__(self, base=16):
        super().__init__()
        b, c2, c4 = base, base * 2, base * 4
        self.stem = conv_bn(3, b)
        self.e1 = ds_conv(b, c2, 2)     # 136x240
        self.e2 = ds_conv(c2, c4, 2)    # 68x120
        self.mid = nn.Sequential(ds_conv(c4, c4), ds_conv(c4, c4))
        self.film = FiLM(c4)
        self.d1 = ds_conv(c4 + c2, c4)  # 68x120 → 136x240
        self.d2 = ds_conv(c4 + b, c2)   # → 272x480
        self.d3 = ds_conv(c2, b)
        self.head = nn.Conv2d(b, 3, 3, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        f = self.film(self.mid(s2))
        f = self.d1(torch.cat([F.interpolate(f, size=s1.shape[-2:], mode="nearest"), s1], 1))
        f = self.d2(torch.cat([F.interpolate(f, size=s0.shape[-2:], mode="nearest"), s0], 1))
        f = self.d3(f)
        return self.head(f)


if __name__ == "__main__":
    net = StudentLowRes()
    print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M")
    x = torch.rand(1, 3, 272, 480)
    with torch.no_grad():
        print("out", tuple(net(x).shape))
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            net(x)
    print(f"272x480 GFLOPs {fc.get_total_flops()/1e9:.2f}")
