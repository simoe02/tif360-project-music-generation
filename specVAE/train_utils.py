import torch
import torch.nn as nn
from pathlib import Path

from dataclasses import dataclass, field

@dataclass
class VAEConfig:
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

    # VAE Model
    base_channels: int         = 32
    latent_channels: int       = 4

    # Training
    epochs: int                = 100
    batch_size: int            = 8
    learning_rate: float       = 1e-4
    weight_decay: float        = 1e-5
    grad_clip: float           = 1.0     # max gradient norm; set to 0.0 to disable

    # KL annealing
    kl_weight_start: float     = 0.0
    kl_weight_end: float       = 1e-4
    kl_warmup_epochs: int      = 20

    # Checkpointing
    checkpoint_dir: Path       = Path("specVAE/checkpoints")
    resume_from: Path | None   = None     # path to a .pt checkpoint to resume

    # DataLoader
    num_workers: int           = 2


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    return device


def kl_weight_at_epoch(epoch: int, cfg: VAEConfig) -> float:
    """
    Linear KL annealing.
    """
    if cfg.kl_warmup_epochs == 0:
        return cfg.kl_weight_end
    t = min(epoch / cfg.kl_warmup_epochs, 1.0)
    return cfg.kl_weight_start + t * (cfg.kl_weight_end - cfg.kl_weight_start)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    latent_std: float | None,
    cfg: VAEConfig,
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
    