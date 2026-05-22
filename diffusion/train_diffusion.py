import torch
import torch.nn as nn
from pathlib import Path
import time

from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from specVAE.vae import SpectrogramVAE
from diffusion.unet import DiffusionUNet
from diffusion.diffusion_model import Diffusion
from diffusion.train_utils import DiffusionConfig, get_device, save_checkpoint, load_checkpoint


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


def run_epoch(
    model: DiffusionUNet,
    diffusion: Diffusion,
    vae: SpectrogramVAE | None,
    latent_std: float | None,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float,
    desc: str,
) -> dict[str, float]:
    """
    Runs one full pass over dataloader. If optimiser is None the pass is treated as validation (no grad).
    If a VAE is provided, inputs are encoded to latents (and rescaled by latent_std)
    before being passed to the diffusion model.
    """
    is_train = optimiser is not None
    model.train(is_train)
    grad_or_nograd = torch.enable_grad() if is_train else torch.no_grad()

    loss_sum = 0.0
    n_batches = 0

    with grad_or_nograd:
        # tqdm progress bar
        bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)

        for mel_spec in bar:
            # Add channel dim ad move to device
            x = mel_spec.unsqueeze(1).to(device)

            # Latent diffusion: encode through the frozen VAE and rescale
            if vae is not None and latent_std is not None:
                with torch.no_grad():
                    x = vae.encode(x) / latent_std

            loss = diffusion.loss(model, x)

            if is_train:
                optimiser.zero_grad()
                loss.backward()
                
                # Clip gradients
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    
                optimiser.step()

            loss_sum += loss.item()
            n_batches += 1
            bar.set_postfix(loss=f"{loss.item():.4f}")

    return {"loss": loss_sum / n_batches}


def train(
    model: DiffusionUNet,
    diffusion: Diffusion,
    vae: SpectrogramVAE | None,
    latent_std: float | None,
    optimiser: torch.optim.Optimizer,
    train_set: Dataset,
    val_set: Dataset,
    cfg: DiffusionConfig,
    device: torch.device | None = None,
    resume_from: Path | None = None,
) -> DiffusionUNet:

    if device is None:
        device = next(model.parameters()).device

    history = {
        "train_loss": [],
        "val_loss":   [],
    }

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"), # Only helps for cuda
        persistent_workers=(cfg.num_workers > 0),
        drop_last=True, # Keeps batch size constant
    )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )

    start_epoch   = 0
    best_val_loss = float("inf")

    if resume_from is not None:
        start_epoch, best_val_loss, history = load_checkpoint(
            resume_from, model, optimiser, device
        )

    mode = "latent" if vae is not None else "pixel"
    print(f"\nStarting {mode}-space diffusion training for {cfg.epochs} epochs\n{'─' * 60}")

    for epoch in range(start_epoch, cfg.epochs + start_epoch):
        t_start = time.time()

        train_metrics = run_epoch(
            model, diffusion, vae, latent_std, train_loader, optimiser, device,
            cfg.grad_clip, desc=f"Epoch {epoch+1:>4}/{cfg.epochs} [train]"
        )
        
        val_metrics = run_epoch(
            model, diffusion, vae, latent_std, val_loader, None, device,
            cfg.grad_clip, desc=f"Epoch {epoch+1:>4}/{cfg.epochs} [val]  "
        )

        elapsed = time.time() - t_start

        print(
            f"Epoch {epoch+1:>4}/{cfg.epochs+start_epoch} | "
            f"train loss={train_metrics['loss']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} | "
            f"{elapsed:.1f}s"
        )

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])

        # Save latest checkpoint every epoch (latent_std is None for diffusion checkpoints)
        save_checkpoint(
            cfg.checkpoint_dir / "latest.pt",
            model, optimiser, epoch, best_val_loss,
            None, cfg, history
        )

        # Save best checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                cfg.checkpoint_dir / "best.pt",
                model, optimiser, epoch, best_val_loss,
                None, cfg, history
            )
            print(f"   New best val loss: {best_val_loss:.4f} — saved best.pt")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return model


# Run to train the diffusion model
if __name__ == "__main__":
    from torch.utils.data import random_split, Subset
    from spec_dataset.dataset import PrecomputedFMASpectrogramDataset

    # Pixel-space diffusion
    cfg = DiffusionConfig(
        vae_checkpoint = None,
        base_channels  = 16,
        channel_mults  = (1, 2, 4),
        attn_stages    = (2,),
        epochs         = 50,
        batch_size     = 4,
    )

    # Latent diffusion
    # cfg = DiffusionTrainConfig(
    #     vae_checkpoint = Path("checkpoints/best.pt"),
    #     base_channels  = 64,
    #     channel_mults  = (1, 2),
    #     attn_stages    = (0, 1),
    #     epochs         = 50,
    #     batch_size     = 16,
    # )
    
    dataset = PrecomputedFMASpectrogramDataset(cfg.precomputed_dir)
    
    # To use small subset for sanity check-training
    indices = [i for i in range(0, 100, 1)]
    dataset = Subset(dataset, indices)
    
    data_fracs = [1 - cfg.val_fraction - cfg.test_fraction, cfg.val_fraction, cfg.test_fraction]
    train_set, val_set, test_set = random_split(dataset, data_fracs)
    
    device = get_device()

    # Load the VAE if latent diffusion
    if cfg.vae_checkpoint is not None:
        vae, latent_std, in_channels = load_vae_for_latent_diffusion(cfg.vae_checkpoint, device)
    
    else:
        vae, latent_std = None, None
        in_channels = 1  # mel spectrograms have 1 channel

    model = DiffusionUNet(
        in_channels   = in_channels,
        base_channels = cfg.base_channels,
        channel_mults = cfg.channel_mults,
        attn_stages   = cfg.attn_stages,
        time_emb_dim  = cfg.time_emb_dim,
    ).to(device)

    diffusion = Diffusion(
        num_timesteps = cfg.num_timesteps,
        schedule      = cfg.schedule,
    ).to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr           = cfg.learning_rate,
        weight_decay = cfg.weight_decay,
    )

    train(
        model, diffusion, vae, latent_std,
        optimiser, train_set, val_set, cfg,
        device=device
    )