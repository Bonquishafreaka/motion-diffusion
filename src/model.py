import torch
import torch.nn as nn
from .blocks import SinusoidalPosEmb, ResBlock3D


class VideoUNet(nn.Module):
    def __init__(self, ch=64, t_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(ch), nn.Linear(ch, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim)
        )
        self.in_conv = nn.Conv3d(1, ch, 3, padding=1)
        # downsample only spatially (stride 1,2,2) to preserve temporal resolution
        self.down1 = ResBlock3D(ch, ch, t_dim)
        self.down2 = ResBlock3D(ch, ch * 2, t_dim)
        self.pool = nn.Conv3d(ch * 2, ch * 2, 3, stride=(1, 2, 2), padding=1)
        self.mid = ResBlock3D(ch * 2, ch * 2, t_dim)
        self.up = nn.ConvTranspose3d(ch * 2, ch * 2, 3, stride=(1, 2, 2),
                                     padding=1, output_padding=(0, 1, 1))
        self.up1 = ResBlock3D(ch * 4, ch, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv3d(ch, 1, 3, padding=1))

    def forward(self, x, t):
        # x: [B, 1, T, H, W]
        t = self.time_mlp(t)
        x = self.in_conv(x)
        h1 = self.down1(x, t)
        h2 = self.down2(h1, t)
        h = self.pool(h2)
        h = self.mid(h, t)
        h = self.up(h)
        h = self.up1(torch.cat([h, h2], dim=1), t)
        return self.out(h)
