import torch
import time

from torch.utils.data import DataLoader
from tqdm import tqdm

from train_utils import TrainConfig, load_checkpoint, kl_weight_at_epoch, save_checkpoint
from vae import SpectrogramVAE

def run_epoch(
    model: SpectrogramVAE,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer | None,
    kl_weight: float,
    device: torch.device,
    grad_clip: float,
    desc: str,
) -> dict[str, float]:
    """
    Runs one full pass over `loader`.
    If optimiser is None the pass is treated as validation (no grad).
    Returns a dict of mean losses for the epoch.
    """
    is_train = optimiser is not None
    model.train(is_train)
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    total_loss_sum = 0
    recon_loss_sum = 0
    kl_loss_sum = 0
    n_batches = 0

    with ctx:
        # Progress bar
        bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
        
        for mel_spec, mean, std in bar:
            # Add channel dim ad move to device
            x = mel_spec.unsqueeze(1).to(device)

            total, recon_l, kl_l, _ = model.loss(x, kl_weight=kl_weight)

            if is_train:
                optimiser.zero_grad()
                total.backward()
                
                # Clip gradients (use if it seems necessary)
                # if grad_clip > 0.0:
                #     nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                
                optimiser.step()

            total_loss_sum += total.item()
            recon_loss_sum += recon_l.item()
            kl_loss_sum += kl_l.item()
            n_batches += 1
            
            bar.set_postfix(
                loss=f"{total.item():.4f}",
                recon=f"{recon_l.item():.4f}",
                kl=f"{kl_l.item():.4f}",
            )

    return {
        "loss":  total_loss_sum / n_batches,
        "recon": recon_loss_sum / n_batches,
        "kl":    kl_loss_sum / n_batches,
    }


def train(
    model: SpectrogramVAE, 
    optimiser: torch.optim.Optimizer, 
    train_loader: DataLoader, 
    val_loader: DataLoader,
    cfg: TrainConfig = TrainConfig(),
    device: torch.device | None = None
) -> SpectrogramVAE:
    start_epoch   = 0
    best_val_loss = float("inf")

    if device is None:
        device = next(model.parameters()).device

    if cfg.resume_from is not None:
        start_epoch, best_val_loss = load_checkpoint(
            cfg.resume_from, model, optimiser, device
        )

    print(f"\nStarting training for {cfg.epochs} epochs\n{'─' * 60}")

    for epoch in range(start_epoch, cfg.epochs):
        kl_w    = kl_weight_at_epoch(epoch, cfg)
        t_start = time.time()

        train_metrics = run_epoch(
            model, train_loader, optimiser, kl_w, device, cfg.grad_clip,
            desc=f"Epoch {epoch+1:>4}/{cfg.epochs} [train]",
        )
        val_metrics = run_epoch(
            model, val_loader, None, kl_w, device, cfg.grad_clip,
            desc=f"Epoch {epoch+1:>4}/{cfg.epochs} [val]  ",
        )

        elapsed = time.time() - t_start

        print(
            f"Epoch {epoch+1:>4}/{cfg.epochs} | "
            f"kl_w={kl_w:.2e} | "
            f"train loss={train_metrics['loss']:.4f} "
            f"(recon={train_metrics['recon']:.4f} kl={train_metrics['kl']:.4f}) | "
            f"val loss={val_metrics['loss']:.4f} "
            f"(recon={val_metrics['recon']:.4f} kl={val_metrics['kl']:.4f}) | "
            f"{elapsed:.1f}s"
        )

        # Save latest checkpoint every epoch
        save_checkpoint(
            cfg.checkpoint_dir / "latest.pt",
            model, optimiser, epoch, best_val_loss, cfg,
        )

        # Save best checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                cfg.checkpoint_dir / "best.pt",
                model, optimiser, epoch, best_val_loss, cfg,
            )
            print(f"   New best val loss: {best_val_loss:.4f} — saved best.pt")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return model