import torch
import torch.nn as nn
from pathlib import Path
import time

from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from specVAE.train_utils import VAEConfig, load_checkpoint, kl_weight_at_epoch, save_checkpoint, get_device
from specVAE.vae import SpectrogramVAE

def run_epoch(
    model: SpectrogramVAE,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer | None,
    kl_weight: float,
    device: torch.device,
    grad_clip: float,
    desc: str
) -> dict[str, float]:
    """
    Runs one full pass over dataloader.
    If optimiser is None the pass is treated as validation (no grad).
    Returns a dict of mean losses for the epoch.
    """
    is_train = optimiser is not None
    model.train(is_train)
    grad_or_nograd = torch.enable_grad() if is_train else torch.no_grad()

    total_loss_sum = 0
    recon_loss_sum = 0
    kl_loss_sum = 0
    n_batches = 0

    with grad_or_nograd:
        # tqdm progress bar
        bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
        
        for mel_spec in bar:
            # Add channel dim ad move to device
            x = mel_spec.unsqueeze(1).to(device)

            total, recon_l, kl_l, _ = model.loss(x, kl_weight=kl_weight)

            if is_train:
                optimiser.zero_grad()
                total.backward()
                
                # Clip gradients
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                
                optimiser.step()

            total_loss_sum += total.item()
            recon_loss_sum += recon_l.item()
            kl_loss_sum += kl_l.item()
            n_batches += 1
            
            bar.set_postfix(
                loss=f"{total.item():.4f}",
                recon=f"{recon_l.item():.4f}",
                kl=f"{kl_l.item():.4f}"
            )

    return {
        "loss":  total_loss_sum / n_batches,
        "recon": recon_loss_sum / n_batches,
        "kl":    kl_loss_sum / n_batches
    }


def train(
    model: SpectrogramVAE, 
    optimiser: torch.optim.Optimizer, 
    train_set: Dataset, 
    val_set: Dataset,
    cfg: VAEConfig = VAEConfig(),
    device: torch.device | None = None,
    resume_from: Path | None = None
) -> SpectrogramVAE:
    
    if device is None:
        device = next(model.parameters()).device
        
    history = {
        "train_loss":  [],
        "train_recon": [],
        "train_kl":    [],
        "val_loss":    [],
        "val_recon":   [],
        "val_kl":      [],
        "kl_weight":   [],
    }

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type=="cuda"), # Only helps for cuda
        persistent_workers=(cfg.num_workers > 0),
        drop_last=True # Keeps batch size constant
    )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type=="cuda"),
        persistent_workers=(cfg.num_workers > 0)
    )
    
    start_epoch   = 0
    best_val_loss = float("inf")

    if resume_from is not None:
        start_epoch, best_val_loss, history = load_checkpoint(
            resume_from, model, optimiser, device
        )

    print(f"\nStarting training for {cfg.epochs} epochs\n{'─' * 60}")

    for epoch in range(start_epoch, cfg.epochs+start_epoch):
        kl_w    = kl_weight_at_epoch(epoch, cfg)
        t_start = time.time()

        train_metrics = run_epoch(
            model, train_loader, optimiser, kl_w, device, cfg.grad_clip,
            desc=f"Epoch {epoch+1:>4}/{cfg.epochs} [train]"
        )
        
        val_metrics = run_epoch(
            model, val_loader, None, kl_w, device, cfg.grad_clip,
            desc=f"Epoch {epoch+1:>4}/{cfg.epochs} [val]  "
        )

        elapsed = time.time() - t_start

        print(
            f"Epoch {epoch+1:>4}/{cfg.epochs+start_epoch} | "
            f"kl_w={kl_w:.2e} | "
            f"train loss={train_metrics['loss']:.4f} "
            f"(recon={train_metrics['recon']:.4f} kl={train_metrics['kl']:.4f}) | "
            f"val loss={val_metrics['loss']:.4f} "
            f"(recon={val_metrics['recon']:.4f} kl={val_metrics['kl']:.4f}) | "
            f"{elapsed:.1f}s"
        )
        
        history["train_loss"].append(train_metrics["loss"])
        history["train_recon"].append(train_metrics["recon"])
        history["train_kl"].append(train_metrics["kl"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_recon"].append(val_metrics["recon"])
        history["val_kl"].append(val_metrics["kl"])
        history["kl_weight"].append(kl_w)

        # Save latest checkpoint every epoch
        save_checkpoint(
            cfg.checkpoint_dir / "latest.pt",
            model, optimiser, epoch, best_val_loss, 
            None, cfg, history
        )

        # Save best checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            
            # Compute latent_std (maybe use in diffusion later on)
            model.eval()
            mus = []
            with torch.no_grad():
                for mel_spec in tqdm(train_loader, desc="computing latent_std", leave=False):
                    x = mel_spec.unsqueeze(1).to(device)
                    mus.append(model.encode(x).cpu())
            latent_std = torch.cat(mus).std().item()
            
            save_checkpoint(
                cfg.checkpoint_dir / "best.pt",
                model, optimiser, epoch, best_val_loss, 
                latent_std, cfg, history
            )
            print(f"   New best val loss: {best_val_loss:.4f} — saved best.pt")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return model

# Run to train model
if __name__ == "__main__":
    from spec_dataset.dataset import PrecomputedFMASpectrogramDataset
    from torch.utils.data import random_split, Subset
    from specVAE.train_utils import get_device
    
    cfg = VAEConfig(
        genres             = ["classical", "instrumental"],
        base_channels      = 32,
        latent_channels    = 4,
        epochs             = 50,
        batch_size         = 4,
        learning_rate      = 1e-4,
        weight_decay       = 1e-5,
        kl_weight_start    = 1e-5,
        kl_weight_end      = 5e-4,
        kl_warmup_epochs   = 5,
        num_workers        = 2
    )
    
    device = torch.device("cpu")
    
    # best = torch.load("checkpoints/best_260519.pt", map_location=device, weights_only=False)
    # cfg = best["config"]
    # cfg.data_dir = Path("data")
    # cfg.precomputed_dir = Path("precomputed")
    # cfg.checkpoint_dir = Path("checkpoints")
    # cfg.batch_size = 8

    dataset = PrecomputedFMASpectrogramDataset(cfg.precomputed_dir)
    
    # To use small subset for sanity check-training
    indices = [i for i in range(0, 100, 1)]
    dataset = Subset(dataset, indices)

    data_fracs = [1 - cfg.val_fraction - cfg.test_fraction, cfg.val_fraction, cfg.test_fraction]
    train_set, val_set, test_set = random_split(dataset, data_fracs)

    device = get_device()
    
    model = SpectrogramVAE(
        base_channels=cfg.base_channels,
        latent_channels=cfg.latent_channels
    ).to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay
    )

    train(
        model, 
        optimiser, 
        train_set, 
        val_set, 
        cfg
    )