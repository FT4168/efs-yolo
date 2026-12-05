"""
EFS-YOLO 自定义模块
-------------------
CBAM           : 通道注意力 + 空间注意力（论文 3.3）
GSConv         : 轻量卷积（论文 3.4.1）
VoVGSCSP       : 由 GSConv 组成的 C3k2 替代块（论文 3.4.2）

用法（必须注册到 ultralytics 的 tasks 命名空间，否则 parse_model 找不到）：
    import efs_modules
    efs_modules.register()
"""
import torch
import torch.nn as nn

from ultralytics.nn.modules import Conv


# ----------------------------------------------------------------------------- 3.3 CBAM
class ChannelAttention(nn.Module):
    """通道注意力：avg/max 双池化 -> 共享 MLP -> sigmoid。"""

    def __init__(self, c1: int, r: int = 16):
        super().__init__()
        hidden = max(8, c1 // r)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=False),
        )
        self.act = nn.Sigmoid()

    def forward(self, x):
        return self.act(self.mlp(self.avgpool(x)) + self.mlp(self.maxpool(x)))


class SpatialAttention(nn.Module):
    """空间注意力：通道维 avg/max 拼接 -> 7x7 卷积 -> sigmoid。"""

    def __init__(self, k: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.max(x, dim=1, keepdim=True)[0]
        return self.act(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """CBAM: F' = M_s(F) ⊗ (M_c(F) ⊗ F)。"""

    def __init__(self, c1: int, c2: int = None, r: int = 16, k: int = 7):
        super().__init__()
        self.ca = ChannelAttention(c1, r)
        self.sa = SpatialAttention(k)

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


# ----------------------------------------------------------------------------- 3.4.1 GSConv
class GSConv(nn.Module):
    """GSConv: 一半通道走标准卷积，另一半走深度可分离卷积，最后拼接 + 通道混洗。"""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, g: int = 1, act: bool = True):
        super().__init__()
        c2_ = max(8, c2 // 2) if c2 > 1 else 1
        self.cv1 = Conv(c1, c2_, k, s, g=g, act=act)
        # 深度可分离：groups 必须 >=1，且整除通道数
        gdw = max(1, _gcd(c2_, c2_))
        self.cv2 = Conv(c2_, c2_, 5, 1, g=gdw, act=act)

    def forward(self, x):
        x1 = self.cv1(x)
        x2 = self.cv2(x1)
        return channel_shuffle(torch.cat((x1, x2), 1), 2)


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def channel_shuffle(x, groups: int = 2):
    b, c, h, w = x.shape
    x = x.reshape(b, groups, c // groups, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.reshape(b, c, h, w)


# ----------------------------------------------------------------------------- 3.4.2 VoVGSCSP
class GSConvBlock(nn.Module):
    """GSConv + 1x1，Slim-Neck 里的基本单元。"""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1):
        super().__init__()
        self.gs = GSConv(c1, c2, k, s)
        self.pw = Conv(c2, c2, 1, 1)

    def forward(self, x):
        return self.pw(self.gs(x))


class VoVGSCSP(nn.Module):
    """VoV-GSCSP：替代 neck 里的 C3k2，用 GSConv 堆叠以降低 FLOPs。"""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__()
        c_ = max(8, int(c2 * e))
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.gs_blocks = nn.Sequential(*[GSConvBlock(c_, c_, 3, 1) for _ in range(max(1, n))])
        self.cv3 = Conv(c_, c2, 1, 1)

    def forward(self, x):
        return self.cv3(self.gs_blocks(self.cv1(x)) + self.cv2(x))


def register():
    """把自定义模块注入 ultralytics.nn.tasks，供 parse_model 的 eval() 解析。"""
    import ultralytics.nn.tasks as tasks

    for name, mod in (("CBAM", CBAM), ("GSConv", GSConv), ("VoVGSCSP", VoVGSCSP),
                      ("GSConvBlock", GSConvBlock), ("ChannelAttention", ChannelAttention),
                      ("SpatialAttention", SpatialAttention)):
        setattr(tasks, name, mod)
    return True
