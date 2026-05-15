from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
import torchaudio
import torch

from data_utils import plot_spectogram

# Constants from FMA Dataset
TRACK_DURATION = 30
SAMPLING_RATE = 44100

class PrecomputedFMASpectrogramDataset(Dataset):
    def __init__(self, precomputed_dir: Path = Path("data/precomputed")) -> None:
        super().__init__()
        self.files = sorted(precomputed_dir.glob("*.pt"))
        self.dataset_mean, self.dataset_std = self._compute_dataset_stats()

    def _compute_dataset_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        cache_path = self.files[0].parent / "dataset_stats.pt"

        if cache_path.exists():
            stats = torch.load(cache_path, weights_only=True)
            return stats["mean"], stats["std"]

        means, stds = [], []
        for f in self.files:
            data = torch.load(f, weights_only=True)
            means.append(data["mean"])
            stds.append(data["std"])

        dataset_mean = torch.stack(means).mean()
        dataset_std  = torch.stack(stds).mean()  # mean of stds, not completely correct but fine

        torch.save({"mean": dataset_mean, "std": dataset_std}, cache_path)
        return dataset_mean, dataset_std

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data = torch.load(self.files[index], weights_only=True)
        return data["mel"], data["mean"], data["std"]

    def __len__(self) -> int:
        return len(self.files)
    
    def plot_example(self) -> None:
        idx = np.random.randint(len(self))
        spec, _, _ = self[idx]
        plot_spectogram(spec.numpy())


# No precompution. Probably not use anymore.
class FMASpectrogramDataset(Dataset):
    """
    Dataset of spectrograms from FMA dataset. Stores paths to .mp3 files and converts
    to mel spectrograms when called (Slow).
    """
    def __init__(self,
            paths: list[Path],
            clip_duration: int = 5,
            target_sr: int = 22050
        ) -> None:
        
        super().__init__()
        
        self.target_sr = target_sr
        self.samples_per_clip = clip_duration * target_sr
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.target_sr,
            n_fft=1024,
            hop_length=256,
            n_mels=128,
            norm='slaney', # To be able to use griffin_lim
            mel_scale='slaney' # To be able to use griffin_lim
        )
        
        self.db_transform = torchaudio.transforms.AmplitudeToDB()
        self.resampler = torchaudio.transforms.Resample(SAMPLING_RATE, self.target_sr)
        
        num_clips = TRACK_DURATION // clip_duration
        self.clips: list[tuple] = []
        
        for path in paths:
            for clip_idx in range(num_clips):

                start_time = clip_idx * clip_duration

                self.clips.append((path, start_time))
        
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, start_time = self.clips[index]

        waveform, sr = torchaudio.load(path)

        # Mono
        waveform = waveform.mean(dim=0)

        # Resample
        if sr != self.target_sr:
            waveform = self.resampler(waveform)

        # Slice the correct clip window
        start_sample = start_time * self.target_sr
        waveform = waveform[start_sample : start_sample + self.samples_per_clip]

        # Pad if needed (e.g. track ended early)
        if waveform.shape[0] < self.samples_per_clip:
            padding = self.samples_per_clip - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        mel_spec = self.mel_transform(waveform)
        mel_spec = mel_spec.clamp(min=1e-6) # To avoid NaN (log(0) = inf)
        mel_spec = self.db_transform(mel_spec)
        
        # Normalize
        mean = mel_spec.mean()
        std  = mel_spec.std().clamp(min=1e-6) # To avoid NaN (1/0 = inf)
        mel_spec = (mel_spec - mean) / std

        return mel_spec, mean, std
    
    def __len__(self) -> int:
        return len(self.clips)
    
    def plot_example(self) -> None:
        idx = np.random.randint(len(self))

        spec, _, _ = self[idx]
        
        plot_spectogram(spec.numpy())


if __name__ == "__main__":
    data = PrecomputedFMASpectrogramDataset(precomputed_dir=Path("precomputed"))