from torch.utils.data import Dataset
import torchaudio
import torch
import matplotlib.pyplot as plt
import librosa
from pathlib import Path
import numpy as np
import pandas as pd
import ast
from griffin_lim import mel_to_waveform

TRACK_DURATION = 30
SAMPLING_RATE = 44100

class FMASpectrogramDataset(Dataset):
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

                self.clips.append(
                    (path, start_time)
                )
        
    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        mel_spec = self.db_transform(mel_spec)
        
        # Normalize
        mean = mel_spec.mean()
        std = mel_spec.std()
        mel_spec = (mel_spec - mean) / std

        return mel_spec, mean, std
    
    def __len__(self) -> int:
        return len(self.clips)
    
    def plot_example(self) -> None:
        idx = np.random.randint(len(self))

        spec, _, _ = self[idx]
        
        plot_spectogram(spec.numpy())


def plot_spectogram(spec: np.ndarray, sr: int = 22050, hop_length: int = 256) -> None:
    librosa.display.specshow(
        spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        cmap="magma"

    )

    plt.colorbar()
    plt.title("Mel Spectrogram")
    plt.tight_layout()
    plt.show()
        

def find_tracks_from_genre(genres: str | list[str]) -> list[Path]:
    all_tracks = pd.read_csv(
        "data/fma_metadata/tracks.csv",
        index_col=0,
        header=[0, 1]
    )

    all_genres = pd.read_csv(
        "data/fma_metadata/genres.csv",
        index_col=0
    )

    if isinstance(genres, str):
        genres = [genres]

    pattern = "|".join(genres)

    found_genres = all_genres[
        all_genres['title'].str.contains(pattern, case=False, na=False)
    ]

    genre_ids = set(found_genres.index)

    matching_tracks = []

    for track_id, genre_str in all_tracks[('track', 'genres_all')].items():

        if pd.isna(genre_str):
            continue

        genre_list = ast.literal_eval(genre_str)

        if any(g in genre_ids for g in genre_list):
            matching_tracks.append(track_id)

    audio_root = Path("data/fma_medium")

    paths = []

    for track_id in matching_tracks:
        track_str = f"{track_id:06d}"
        subdir = track_str[:3]

        path = audio_root / subdir / f"{track_str}.mp3"

        if path.exists():
            paths.append(path)

    print(found_genres[['title']])
    print(f"Found {len(paths)} tracks for genres {genres} in fma_medium")

    return paths
        
        
if __name__ == "__main__":
    genres = ["classical", "instrumental"]
    
    classical_paths = find_tracks_from_genre(genres)
    print(len(classical_paths))
    
    print(classical_paths[0])
    
    dataset = FMASpectrogramDataset(classical_paths, clip_duration=5, target_sr=22050)
    
    spec, mean, std = dataset[0]
    print(mean)
    print(std)
    
    plot_spectogram(spec.numpy())
    
    waveform = mel_to_waveform(spec, mean, std, save=True)
    
    