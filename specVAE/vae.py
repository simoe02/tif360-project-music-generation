import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    """
    Residual block (pre-norm activation) with a skip connection:
        GN -> GELU -> Conv -> GN -> GELU -> Conv -> Skip
    
        input shape: (B, channels, input_height, input_width)
        Output shape: (B, channels, input_height, input_width)    
    """
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(32, channels)
        
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), # Bias does nothing because of Groupnorm
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DownBlock(nn.Module):
    """
    Channel proj -> ResBlock -> Conv with stride
    
    input shape: (B, in_ch, input_height, input_width)
    output shape: (B, out_ch, input_height // 2, input_width // 2) # Correct?
    """
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            ResBlock(out_ch), # Maybe add GELE and GN after
            nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1, bias=False)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UpBlock(nn.Module):
    """
    Upsample by 2 -> Channel Proj -> ResBlock
    
    Input shape: (B, in_ch, input_height, input_width)
    Output shape: (B, out_ch, input_height * 2, input_width * 2)
    """
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            ResBlock(out_ch)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Encoder(nn.Module):
    """
    (B, 1, H, W)  -> (B, 4C, H/8, W/8) -> mu (B, C_lat, H/8, W/8),  log_var (B, C_lat, H/8, W/8)
    
    Mel spectrogram: 
        H = n_mels
        W = sr * clip_length // hop_length

    3 down-blocks with channel progression:  1 -> C -> 2C -> 4C
    """
    def __init__(self, base_channels: int, latent_channels: int) -> None:
        super().__init__()
        C = base_channels

        self.blocks = nn.Sequential(
            DownBlock(1,   C),    # -> (B, C, H/2, W/2)
            DownBlock(C,   C*2),  # -> (B, 2C, H/4, W/4)
            DownBlock(C*2, C*4),  # -> (B, 4C, H/8, W/8)
            ResBlock(C*4)         # extra ResBlock at bottleneck
        )

        # Proj to C_lat
        self.conv_mu      = nn.Conv2d(C*4, latent_channels, 1)
        self.conv_log_var = nn.Conv2d(C*4, latent_channels, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(x)
        return self.conv_mu(h), self.conv_log_var(h)


class Decoder(nn.Module):
    """
    (B, C_lat, H/8, W/8) -> (B, 4C, H/8, W/8) -> (B, 1, H, W)

    Mirrors the encoder (3 up-blocks).
    """
    def __init__(self, base_channels: int, latent_channels: int) -> None:
        super().__init__()
        C = base_channels

        self.proj_in = nn.Conv2d(latent_channels, C*4, 1) # -> (B, 4C, H/8, W/8)

        self.blocks = nn.Sequential(
            ResBlock(C*4),        # -> (B, 4C, H/8, W/8)
            UpBlock(C*4, C*2),    # -> (B, 2C, H/4, W/4)
            UpBlock(C*2, C),      # -> (B, C, H/2, W/2)
            UpBlock(C,   C)       # -> (B, C, H, W)
        )

        self.head = nn.Sequential(
            nn.GroupNorm(min(32, C), C),
            nn.GELU(),
            nn.Conv2d(C, 1, 3, padding=1)  # -> (B, 1, H, W) (Reconstructed spectrograms)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(z)
        h = self.blocks(h)
        return self.head(h)


class SpectrogramVAE(nn.Module):
    """
    Final VAE.

    base_channels: determines number of channels in all convolutions. Higher means more
    parameters but maybe better reconstruction.
    
    latent_channels: number of channels in the latent space (bottleneck). 
    Shape of latent space = (latent_channels, H/8, W/8)
    """
    def __init__(self, base_channels: int = 16, latent_channels: int = 4) -> None:
        super().__init__()
        
        self.encoder = Encoder(base_channels, latent_channels)
        self.decoder = Decoder(base_channels, latent_channels)

    def reparameterise(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Create latent space. Stochastically if training, deterministically for eval/inference.
        What makes it a Variational autoencoder
        """
        if self.training:
            std = torch.exp(0.5 * log_var)
            return mu + torch.randn_like(std) * std
        return mu

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x : (B, 1, H, W)
        Returns (recon, mu, log_var)
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterise(mu, log_var)
        recon = self.decoder(z)

        # Interpolate to input shape if reconstructed shape is of by one
        if recon.shape != x.shape:
            recon = F.interpolate(recon, size=x.shape[-2:], mode="bilinear", align_corners=False)

        return recon, mu, log_var

    def loss(
        self,
        x: torch.Tensor,
        kl_weight: float = 1e-4
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        ELBO = recon_loss + kl_weight * KL

        Returns (total_loss, recon_loss, kl_loss, reconstruction_tensor).
        """
        recon, mu, log_var = self(x)

        recon_loss = F.smooth_l1_loss(recon, x, reduction="mean")

        # KL per element, then mean over the whole latent volume
        kl_per_element = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
        kl_loss = kl_per_element.mean()

        total_loss = recon_loss + kl_weight * kl_loss
        
        return total_loss, recon_loss, kl_loss, recon

    @torch.no_grad()
    def sample(
        self,
        latent_shape: tuple[int, int, int],
        n: int = 1,
        device: str = "cpu"
    ) -> torch.Tensor:
        """
        Sample n spectrograms from the prior N(0, I).
        latent_shape = (latent_channels, H/8, W/8)
        """
        z = torch.randn(n, *latent_shape, device=device)
        return self.decoder(z)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the posterior mean (no sampling).
        """
        mu, _ = self.encoder(x)
        return mu

    
if __name__ == "__main__":
    from specVAE.train_utils import VAEConfig
    from torchinfo import summary
    
    cfg = VAEConfig()
    model = SpectrogramVAE(base_channels=cfg.base_channels, latent_channels=cfg.latent_channels)
    
    H, W = 100, 472
    
    summary(model, input_size=(cfg.batch_size, 1, H, W))
    print()
    
    x = torch.randn(4, 1, H, W)

    total, recon_l, kl_l, recon = model.loss(x)

    print(f"Input: {x.shape}")
    print(f"Recon: {recon.shape}")
    print(f"Latent (mu): {model.encoder(x)[0].shape}")
    print(f"Total loss: {total.item():.4f}")
    print(f"Recon loss: {recon_l.item():.4f}")
    print(f"KL loss: {kl_l.item():.4f}")

    sample = model.sample(latent_shape=(4, H//8, W//8), n=2)
    print(f"Sampled: {sample.shape}")
    