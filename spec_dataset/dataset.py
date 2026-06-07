from pathlib import Path
from tqdm import tqdm

import torch
from torch.utils.data import Dataset

class SpecDataset(Dataset):
    """
    PyTorch dataset of precomputed spectrograms. Normalizes spectrograms from dataset statistics.
    """
    def __init__(self, precomputed_dir: Path) -> None:
        super().__init__()
        self.files = sorted(precomputed_dir.glob("*.pt"))
        
        # Filter out the stats file
        self.files = [f for f in self.files if f.name != "dataset_stats.pt"]
        
        self.mean, self.std = self._compute_or_load_stats()
    
    def _compute_or_load_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self.files[0].parent / "dataset_stats.pt"
        
        if cache.exists():
            stats = torch.load(cache, weights_only=True)
            return stats["mean"], stats["std"]

        # Compute mean and std of whole dataset
        sums = 0.0
        squares = 0.0
        n = 0
        for f in tqdm(self.files, desc="Computing dataset stats"):
            mel_spec = torch.load(f, weights_only=True)
            sums += mel_spec.sum().item()
            squares += (mel_spec ** 2).sum().item()
            n += mel_spec.numel()
            
        mean = torch.tensor(sums / n)
        std = torch.tensor((squares / n - mean.item() ** 2) ** 0.5).clamp(min=1e-6)
        torch.save({"mean": mean, "std": std}, cache)
        return mean, std
    
    def __getitem__(self, index: int) -> torch.Tensor:
        mel_spec = torch.load(self.files[index], weights_only=True)
        
        # Standardize before return
        return (mel_spec - self.mean) / self.std

    def __len__(self) -> int:
        return len(self.files)


if __name__ == "__main__":
    import os
    from spec_dataset.data_utils import precompute_spectrograms
    
    # Create dataset from precomputed_small
    precomputed_dir=Path("spec_dataset/precomputed_small")
    
    if not os.path.exists(precomputed_dir):
        precompute_spectrograms(genres=None, precomputed_dir=precomputed_dir)
    
    data = SpecDataset(precomputed_dir=Path("spec_dataset/precomputed_small"))
    print("Number of clips: len(data)")