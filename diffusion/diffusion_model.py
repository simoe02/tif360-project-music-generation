import math
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

def cosine_alpha_bars(T: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine noise schedule (Improved DDPM, Nichol & Dhariwal 2021).

    Returns a length-(T+1) tensor of alpha_bar values with alpha_bars[0] = 1.
    """
    t = torch.linspace(0, T, T + 1)
    f = torch.cos(((t / T + s) / (1 + s)) * math.pi / 2) ** 2
    alpha_bars = f / f[0]
    return alpha_bars


def linear_betas(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Linear beta schedule (original DDPM)."""
    return torch.linspace(beta_start, beta_end, T)


class Diffusion(nn.Module):
    """
    DDPM forward process + epsilon-prediction loss + DDIM sampler.

    The model is expected to predict the noise epsilon added to x_0:
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        model(x_t, t) -> epsilon_hat
        loss = MSE(epsilon_hat, epsilon)

    Works the same for pixel-space diffusion (x is a spectrogram) and 
    latent-space diffusion (x is a VAE latent code).

    Buffers (alpha_bars etc) are registered so .to(device) moves them.
    """
    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule: str = "cosine",
    ) -> None:
        super().__init__()
        self.T = num_timesteps

        if schedule == "cosine":
            ab_full = cosine_alpha_bars(num_timesteps)           # length T+1
            alphas = ab_full[1:] / ab_full[:-1]                  # length T
            betas = (1 - alphas).clamp(max=0.999)                # For numerical stability
            alphas = 1 - betas
            alpha_bars = torch.cumprod(alphas, dim=0)                             # length T
            
        elif schedule == "linear":
            betas = linear_betas(num_timesteps)
            alphas = 1 - betas
            alpha_bars = torch.cumprod(alphas, dim=0)
            
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        # Register as buffers so .to(device) moves them automatically.
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1 - alpha_bars))

    def add_noise(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward process q(x_t | x_0):
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

        x_0: (B, C, H, W)
        t:   (B,) , integer timesteps in [0, T)
        Returns (x_t, noise). Noise is sampled from N(0, I) if not provided.
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_ab    = self.sqrt_alpha_bars[t][:, None, None, None]
        sqrt_1m_ab = self.sqrt_one_minus_alpha_bars[t][:, None, None, None]

        return sqrt_ab * x_0 + sqrt_1m_ab * noise, noise

    def loss(self, model: nn.Module, x_0: torch.Tensor) -> torch.Tensor:
        """
        Standard epsilon-prediction MSE loss.
        Samples a random timestep t ~ Uniform[0, T) and Gaussian noise per item.

        x_0: (B, C, H, W), clean sample (mel_spec or latent=
        """
        B = x_0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x_0.device)
        x_t, noise = self.add_noise(x_0, t)
        noise_pred = model(x_t, t)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        device: torch.device,
        num_steps: int = 50,
        eta: float = 0.0,
        clip_x0: float | None = 4.0,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        DDIM sampling. Samples in num_steps steps regardless of training T.

        shape:     full output shape, e.g. (B, 1, 100, 472) for pixel-space
                   or (B, 4, 13, 59) for latent-space.
        num_steps: number of denoising steps (typically 20-100).
        eta:       0.0 = deterministic DDIM, 1.0 = stochastic (DDPM-like).
        clip_x0:   if not None, clip the x_0 prediction to [-clip_x0, clip_x0]
                    at every step. Helps for undertrained models where
                    eps_hat is noisy and gets amplified by 1/sqrt(alpha_bar).
                    Set to None to disable.

        Returns x_0_hat of the given shape.
        """
        model.eval()

        # Pick num_steps + 1 evenly-spaced timestep indices in [0, T-1].
        # We iterate from the noisiest (t = T-1) down to the cleanest (t = 0).
        step_indices = torch.linspace(0, self.T - 1, num_steps + 1).long().to(device)

        # Random noise
        x_t = torch.randn(shape, device=device)

        iterator = list(reversed(range(num_steps)))
        if show_progress:
            iterator = tqdm(iterator, desc="DDIM sampling", leave=False)

        for i in iterator:
            t_cur  = step_indices[i + 1]  # noisier timestep
            t_next = step_indices[i]      # cleaner timestep (next in denoising)

            ab_cur  = self.alpha_bars[t_cur]
            ab_next = self.alpha_bars[t_next]

            # Predict noise at current timestep
            t_batch = t_cur.expand(shape[0])
            eps_hat = model(x_t, t_batch)

            # Predict x_0 from x_t and predicted noise
            x_0_hat = (x_t - torch.sqrt(1 - ab_cur) * eps_hat) / torch.sqrt(ab_cur)
            
            if clip_x0 is not None:
                x_0_hat = x_0_hat.clamp(-clip_x0, clip_x0)

            # DDIM update with eta-controlled stochasticity
            sigma = eta * torch.sqrt(
                (1 - ab_next) / (1 - ab_cur) * (1 - ab_cur / ab_next)
            )
            noise = torch.randn_like(x_t) if eta > 0 else 0.0
            x_t = (
                torch.sqrt(ab_next) * x_0_hat
                + torch.sqrt(torch.clamp(1 - ab_next - sigma ** 2, min=0.0)) * eps_hat
                + sigma * noise
            )

        return x_t


# Sanity check
if __name__ == "__main__":
    from diffusion.unet import DiffusionUNet
    from diffusion.train_utils import DiffusionConfig

    device = torch.device("cpu")
    cfg = DiffusionConfig()

    # Diffusion schedule
    diff = Diffusion(num_timesteps=1000, schedule="cosine").to(device)
    print("Cosine schedule:")
    print(f"  alpha_bars[0]   = {diff.alpha_bars[0].item():.6f}  (close to 1: nearly clean)")
    print(f"  alpha_bars[500] = {diff.alpha_bars[500].item():.6f}")
    print(f"  alpha_bars[-1]  = {diff.alpha_bars[-1].item():.6f}  (close to 0: nearly pure noise)")

    # Pixel-space, (1, 100, 472)
    print()
    print("Pixel-space forward pass:")
    model_px = DiffusionUNet(
        in_channels=1, base_channels=32, channel_mults=(1, 2, 4), attn_stages=(2,)
    ).to(device)

    x = torch.randn(cfg.batch_size, 1, 100, 472)
    loss = diff.loss(model_px, x)
    print(f"  loss = {loss.item():.4f}")

    samples = diff.sample(model_px, (cfg.batch_size, 1, 100, 472), device=device, num_steps=10, show_progress=False)
    print(f"  sampled shape = {samples.shape}  (expect [{cfg.batch_size}, 1, 100, 472])")

    # Latent-space, (4, 13, 59)
    print("\nLatent-space forward pass:")
    model_lat = DiffusionUNet(
        in_channels=4, base_channels=64, channel_mults=(1, 2), attn_stages=(0, 1)
    ).to(device)

    z = torch.randn(cfg.batch_size, 4, 13, 59)
    loss = diff.loss(model_lat, z)
    print(f"  loss = {loss.item():.4f}")

    samples = diff.sample(model_lat, (cfg.batch_size, 4, 13, 59), device=device, num_steps=10, show_progress=False)
    print(f"  sampled shape = {samples.shape}  (expect [{cfg.batch_size}, 4, 13, 59])")