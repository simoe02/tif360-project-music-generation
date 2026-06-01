import torch
import torch.nn as nn
from pathlib import Path

from dataclasses import dataclass, field
from specVAE.vae import SpectrogramVAE

@dataclass
class DiffusionConfig:
    """
    Config class for keeping track of configuration parameters during training of different models.
    """
    # Data
    genres: list[str]          = field(default_factory=lambda: ["Rock"])
    clip_duration: int         = 5
    target_sr: int             = 24000  # Has to be fixed for use with BigVGAN
    n_fft: int                 = 1024   # Has to be fixed for use with BigVGAN
    hop_length: int            = 256    # Has to be fixed for use with BigVGAN
    n_mels: int                = 100    # Has to be fixed for use with BigVGAN
    val_fraction: float        = 0.1
    test_fraction: float       = 0.1
    data_dir: Path             = Path("data")
    use_small: bool            = False
    precomputed_dir: Path      = Path("spec_dataset/precomputed")

    # Diffusion U-Net
    base_channels: int                  = 32
    channel_mults: tuple[int, ...]      = (1, 2, 4)
    attn_stages: tuple[int, ...]        = (2,)
    time_emb_dim: int                   = 256

    # Diffusion schedule
    num_timesteps: int         = 1000
    schedule: str              = "cosine"     # "cosine" or "linear"

    # Path to VAE checkpoint file. If None -> Latent diffusion
    vae_checkpoint: Path | None = None

    # Training
    epochs: int                = 100
    batch_size: int            = 8      # Can use higher with latent diffusion?
    learning_rate: float       = 1e-4
    weight_decay: float        = 1e-5
    grad_clip: float           = 1.0

    # Checkpointing
    checkpoint_dir: Path       = Path("diffusion/checkpoints")
    resume_from: Path | None   = None

    # DataLoader
    num_workers: int           = 2       # Use higher with larger CPUs


def load_vae_for_latent_diffusion(
    checkpoint_path: Path,
    device: torch.device
) -> tuple[SpectrogramVAE, float, int]:
    """
    Load a trained VAE for use in latent diffusion.

    Returns (vae, latent_std, latent_channels). The VAE is frozen, in eval
    mode, and on the given device.
    """
    print(f"Loading VAE from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    vae_cfg = ckpt["config"]
    vae = SpectrogramVAE(
        base_channels=vae_cfg.base_channels,
        latent_channels=vae_cfg.latent_channels,
    )
    vae.load_state_dict(ckpt["model"])
    vae.eval()
    vae.requires_grad_(False)
    vae.to(device)

    latent_std = ckpt.get("latent_std")
    if latent_std is None:
        raise ValueError(
            "VAE checkpoint has no latent_std."
        )
    print(f"   latent_channels = {vae_cfg.latent_channels} | latent_std = {latent_std:.4f}")
    return vae, latent_std, vae_cfg.latent_channels


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    return device


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    latent_std: float | None,
    cfg: DiffusionConfig,
    history: dict
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":          epoch,
        "model":          model.state_dict(),
        "optimiser":      optimiser.state_dict(),
        "best_val_loss":  best_val_loss,
        "latent_std":     latent_std,
        "config":         cfg,
        "history":        history
    }, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    device: torch.device
) -> tuple[int, float, dict]:
    """
    Returns (start_epoch, best_val_loss).
    """
    print(f"Resuming from {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    optimiser.load_state_dict(checkpoint["optimiser"])
    return (
        checkpoint["epoch"] + 1, 
        checkpoint["best_val_loss"], 
        checkpoint["history"]
    )


if __name__ == "__main__":
    pass
