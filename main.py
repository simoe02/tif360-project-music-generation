from pathlib import Path
from torchinfo import summary
import torch
from torch.utils.data import random_split, DataLoader

from data_utils import precompute_spectrograms
from dataset import PrecomputedFMASpectrogramDataset

from vae import SpectrogramVAE

from train_utils import get_device, TrainConfig
from train import train

if __name__ == "__main__":

    # Create config
    cfg = TrainConfig(
        genres             = ["classical", "instrumental"],
        clip_duration      = 5,
        target_sr          = 22050,
        val_fraction       = 0.1,
        test_fraction      = 0.1,
        base_channels      = 32,
        latent_channels    = 4,
        epochs             = 50,
        batch_size         = 16,
        learning_rate      = 1e-4,
        weight_decay       = 1e-5,
        grad_clip          = 1.0,
        kl_weight_start    = 1e-5,
        kl_weight_end      = 5e-4,
        kl_warmup_epochs   = 10,
        checkpoint_dir     = Path("checkpoints"),
        resume_from        = None,
        num_workers        = 2
    )

    precomputed_dir = Path("precomputed")
    # precompute_spectrograms(cfg.genres, clip_duration=cfg.clip_duration, target_sr=cfg.target_sr, output_dir=precomputed_dir)

    dataset = PrecomputedFMASpectrogramDataset(precomputed_dir)

    data_fracs = [1 - cfg.val_fraction - cfg.test_fraction, cfg.val_fraction, cfg.test_fraction]
    train_set, val_set, test_set = random_split(dataset, data_fracs)

    device = get_device()

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type=="cuda"), # Only helps for cuda
        persistent_workers=(cfg.num_workers > 0),
        drop_last=True, # Keeps batch size constant
    )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type=="cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )

    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type=="cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )

    print(f"Train clips: {len(train_set)}  |  Val clips: {len(val_set)} | Test clips: {len(test_set)}")

    model = SpectrogramVAE(base_channels=cfg.base_channels, latent_channels=cfg.latent_channels).to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    # dummy, mean, std = dataset[0]
    # summary(model, input_size=(cfg.batch_size, 1, dummy.shape[0], dummy.shape[1]))

    train(model, optimiser, train_loader, val_loader, cfg=cfg, device=device)