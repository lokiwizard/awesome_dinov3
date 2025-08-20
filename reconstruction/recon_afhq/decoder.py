import torch
import torch.nn as nn


import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------- utils ----------- #
class LayerNorm2d(nn.Module):
    """LayerNorm over channel dim for 2D features: [B,C,H,W]."""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):  # [B,C,H,W]
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1)            # [B,H,W,C]
        x = self.ln(x)
        x = x.permute(0, 3, 1, 2)            # [B,C,H,W]
        return x

class MHSA2D(nn.Module):
    """
    Multi-Head Self-Attention on 2D feature map (flatten H*W tokens).
    仅在低分辨率使用，避免计算爆炸。
    """
    def __init__(self, dim, heads=8, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):  # [B,C,H,W]
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]                # [B,heads,d,HW]
        attn = (q.transpose(-2, -1) @ k) * self.scale            # [B,heads,HW,HW]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1)    # [B,heads,d,HW]
        out = out.reshape(B, C, H, W)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

class ConvResBlock(nn.Module):
    """DW-Conv 强化局部纹理的轻量残差块。"""
    def __init__(self, dim, expand=2, se=False):
        super().__init__()
        hidden = int(dim * expand)
        self.norm1 = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, hidden, 1)
        self.act  = nn.GELU()
        self.dw   = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)  # depthwise
        self.pw2 = nn.Conv2d(hidden, dim, 1)
        self.se = None
        if se:
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim // 8, 1), nn.GELU(),
                nn.Conv2d(dim // 8, dim, 1), nn.Sigmoid()
            )

    def forward(self, x):
        identity = x
        x = self.norm1(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.dw(x)
        x = self.act(x)
        x = self.pw2(x)
        if self.se is not None:
            x = x * self.se(identity)
        return identity + x

class AttnConvBlock(nn.Module):
    """(LN + MHSA) + ConvResBlock 的组合，先全局建模再局部细化。"""
    def __init__(self, dim, heads=8, use_attn=True, se=False):
        super().__init__()
        self.use_attn = use_attn
        self.norm_attn = LayerNorm2d(dim)
        self.attn = MHSA2D(dim, heads=heads) if use_attn else nn.Identity()
        self.conv = ConvResBlock(dim, expand=2, se=se)

    def forward(self, x):
        if self.use_attn:
            x = x + self.attn(self.norm_attn(x))
        x = self.conv(x)
        return x

class UpBlock(nn.Module):
    """上采样 ×2 + 通道压缩 + AttnConvBlock"""
    def __init__(self, in_ch, out_ch, heads=8, use_attn=True, se=False):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv_in = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.block = AttnConvBlock(out_ch, heads=heads, use_attn=use_attn, se=se)

    def forward(self, x):
        x = self.up(x)
        x = self.conv_in(x)
        x = self.block(x)
        return x

# ----------- Decoder ----------- #
class DinoVitDecoder(nn.Module):
    """
    输入: [B, C, P, P]
    通过 K 次上采样(×2)恢复到: [B, out_channels, P*2^K, P*2^K]
    - 低分辨率阶段启用自注意力(默认前2层)，高分辨率仅卷积细化，稳定高效
    """
    def __init__(
        self,
        in_channels: int,          # = ViT embedding dim (e.g., 768)
        out_channels: int = 3,     # 输出图像通道
        base_channels: int = 256,  # 第一层通道数
        num_upsamples: int = 4,    # 上采样次数；P*(2**K) = 目标边长
        heads: int = 8,
        attn_stages: int = 2,      # 仅在前 attn_stages 个 UpBlock 使用注意力
        se: bool = False
    ):
        super().__init__()
        chs = []
        # 把输入通道拉到 base_channels，便于后续金字塔
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 1, bias=False),
            LayerNorm2d(base_channels),
            nn.GELU(),
            ConvResBlock(base_channels, se=se),
        )
        ch_in = base_channels
        # 构建金字塔
        blocks = []
        for i in range(num_upsamples):
            ch_out = max(base_channels // (2 ** (i+1)), 32)
            use_attn = (i < attn_stages)               # 仅前面几层使用注意力
            blocks.append(UpBlock(ch_in, ch_out, heads=heads, use_attn=use_attn, se=se))
            chs.append(ch_out)
            ch_in = ch_out
        self.pyramid = nn.Sequential(*blocks)

        # 尾部细化 & 输出头
        self.refine = nn.Sequential(
            ConvResBlock(ch_in, se=se),
            nn.Conv2d(ch_in, ch_in, 3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Conv2d(ch_in, out_channels, 1)

    def forward(self, x):  # x: [B,C,P,P]
        x = self.stem(x)
        x = self.pyramid(x)
        x = self.refine(x)
        x = self.head(x)
        return x

# ----------- minimal test ----------- #
if __name__ == "__main__":
    B, C, P = 2, 384, 16           # 输入 [B,768,16,16]
    K = 4                          # 上采样4次，输出边长 16*2^4 = 256
    dec = DinoVitDecoder(in_channels=C, out_channels=3,
                         base_channels=256, num_upsamples=K,
                         heads=8, attn_stages=2, se=False)
    x = torch.randn(B, C, P, P)
    y = dec(x)
    print(y.shape)


