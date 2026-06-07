import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalTimeEmbedding(nn.Module):
    """
    Sinusoidal positional embedding for the diffusion timestep.

    Input shape:  (B,)
    Output shape: (B, time_emb_dim)
    """
    def __init__(self, time_emb_dim: int) -> None:
        super().__init__()
        assert time_emb_dim % 2 == 0, "embedding dim must be even"
        self.dim = time_emb_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / half
        )
        args = t.float()[:, None] * freqs[None, :]    # (B, half)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    """
    Residual block (pre-norm activation) with an added time embeddning and a skip connection:
        GN -> GELU -> Conv -> (+ time_proj) -> GN -> GELU -> Conv -> + skip

    The time embedding is projected to `out_ch` channels and broadcast across
    spatial dims. If in_ch != out_ch, the skip uses a 1x1 projection.

    Input shapes:  
        x: (B, in_ch, H, W),
        t_emb: (B, time_emb_dim)
    Output shape:  (B, out_ch, H, W)
    """
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int) -> None:
        super().__init__()
        groups_in  = min(32, in_ch)
        groups_out = min(32, out_ch)

        self.norm1 = nn.GroupNorm(groups_in, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)

        self.time_proj = nn.Linear(time_emb_dim, out_ch)

        self.norm2 = nn.GroupNorm(groups_out, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)

        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = h + self.time_proj(F.gelu(t_emb))[:, :, None, None]
        h = self.conv2(F.gelu(self.norm2(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """
    Self-attention block with residual connection. Spatial positions (H*W) are
    treated as the sequence dimension.

    Input shape:  (B, C, H, W)
    Output shape: (B, C, H, W)
    """
    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x).view(B, C, H * W).transpose(1, 2) # (B, HW, C)
        h, _ = self.attn(h, h, h)
        h = h.transpose(1, 2).view(B, C, H, W)
        return x + h


class DownBlock(nn.Module):
    """
    ResBlock (+ optional self-attention) -> strided 3x3 Conv

    Stores the pre-downsample feature as a U-Net skip connection.

    Input shape:  (B, in_ch, H, W)
    Output shapes: 
        h_down: (B, out_ch, ceil(H/2), ceil(W/2)),
        h_skip: (B, out_ch, H, W)
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_emb_dim: int,
        use_attn: bool = False,
    ) -> None:
        super().__init__()
        self.res  = ResBlock(in_ch, out_ch, time_emb_dim)
        self.attn = AttnBlock(out_ch) if use_attn else nn.Identity()
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1, bias=False)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.attn(self.res(x, t_emb))
        return self.down(h), h


class UpBlock(nn.Module):
    """
    Upsample by 2 -> match skip's spatial shape -> concat skip -> ResBlock (+ optional attn)

    The upsampled feature can differ from the skip by one pixel when the input
    sizes aren't powers of two (e.g. W=431), so we interpolate to the skips shape before concatenating.

    Input shapes:  
        x: (B, in_ch, H, W),
        skip: (B, skip_ch, 2H, 2W)
    Output shape:  (B, out_ch, skip_H, skip_W)
    """
    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        time_emb_dim: int,
        use_attn: bool = False,
    ) -> None:
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="nearest")
        self.res  = ResBlock(in_ch + skip_ch, out_ch, time_emb_dim)
        self.attn = AttnBlock(out_ch) if use_attn else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        if h.shape[-2:] != skip.shape[-2:]:
            h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
        h = torch.cat([h, skip], dim=1)
        return self.attn(self.res(h, t_emb))


class DiffusionUNet(nn.Module):
    """
    U-Net for diffusion. The same class is used for both pixel-space and
    latent-space diffusionm only the config changes.

    in_channels:    1 for mel spectrograms, latent_channels for latent diffusion
    base_channels:  feature width at the input stage, can use higher for latent
    channel_mults:  multipliers at each down stage; len defines number of down/up stages, use more for pixel
    attn_stages:    stage indices that use self-attention, use (2,) for pixel and (1, 2) for latent
    time_emb_dim:   width of the timestep embedding MLP
    """
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        attn_stages: tuple[int, ...] = (2,),
        time_emb_dim: int = 256,
    ) -> None:
        super().__init__()
        C = base_channels
        channels = [C * m for m in channel_mults]   # e.g. [C, 2C, 4C]

        # Timestep embedding: sinusoidal -> small MLP
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(C),
            nn.Linear(C, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Input projection
        self.conv_in = nn.Conv2d(in_channels, channels[0], 3, padding=1)

        # Encoder (down path)
        self.down_blocks = nn.ModuleList()
        in_ch = channels[0]
        for i, out_ch in enumerate(channels):
            self.down_blocks.append(
                DownBlock(in_ch, out_ch, time_emb_dim, use_attn=(i in attn_stages))
            )
            in_ch = out_ch

        # Bottleneck: ResBlock -> Self-Attn -> ResBlock
        bot_ch = channels[-1]
        self.mid_res1 = ResBlock(bot_ch, bot_ch, time_emb_dim)
        self.mid_attn = AttnBlock(bot_ch)
        self.mid_res2 = ResBlock(bot_ch, bot_ch, time_emb_dim)

        # Decoder (up path)
        self.up_blocks = nn.ModuleList()
        in_ch = bot_ch
        for i in reversed(range(len(channels))):
            skip_ch = channels[i]
            out_ch  = channels[max(i - 1, 0)]
            self.up_blocks.append(
                UpBlock(in_ch, skip_ch, out_ch, time_emb_dim, use_attn=(i in attn_stages))
            )
            in_ch = out_ch

        # Output head: predict noise of the same shape and channels as the input
        self.head = nn.Sequential(
            nn.GroupNorm(min(32, channels[0]), channels[0]),
            nn.GELU(),
            nn.Conv2d(channels[0], in_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x : (B, in_ch, H, W), noisy input
        t : (B,) , integer timesteps in [0, T)
        Returns predicted noise of the same shape as x.
        """
        input_shape = x.shape[-2:]
        t_emb = self.time_emb(t)

        h = self.conv_in(x)

        skips = []
        for block in self.down_blocks:
            h, skip = block(h, t_emb)
            skips.append(skip)

        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, t_emb)

        for block in self.up_blocks:
            h = block(h, skips.pop(), t_emb)

        out = self.head(h)

        # Safety net for odd input sizes (e.g. W=431 with 3 down-stages)
        if out.shape[-2:] != input_shape:
            out = F.interpolate(out, size=input_shape, mode="bilinear", align_corners=False)

        return out


# Sanity check
if __name__ == "__main__":
    from torchinfo import summary
    from diffusion.train_utils import DiffusionConfig

    cfg = DiffusionConfig()

    # Pixel-space: noise prediction on raw mel spectrograms (1, 100, 472)
    # print("Pixel-space UNet:")
    # model_px = DiffusionUNet(
    #     in_channels=1,
    #     base_channels=32,
    #     channel_mults=(1, 2, 4),
    #     attn_stages=(2,), # attention only at bottleneck
    # )
    # x_px = torch.randn(cfg.batch_size, 1, 100, 472)
    t    = torch.randint(0, 1000, (cfg.batch_size,))
    # summary(model_px, input_data=(x_px, t))

    # out_px = model_px(x_px, t)
    # print(f"\nPixel-space output shape: {out_px.shape}  (expect [{cfg.batch_size}, 1, 100, 472])")

    # Latent-space: noise prediction on VAE latents (latent_channels, 13, 59)
    print()
    print("Latent-space UNet:")
    model_lat = DiffusionUNet(
        in_channels=8,
        base_channels=128,
        channel_mults=(1, 2),
        attn_stages=(0, 1), # attention at every stage, smaller tensors
    )
    x_lat = torch.randn(cfg.batch_size, 8, 13, 59)
    summary(model_lat, input_data=(x_lat, t))

    out_lat = model_lat(x_lat, t)
    print(f"\nLatent-space output shape: {out_lat.shape}  (expect [{cfg.batch_size}, 4, 13, 59])")