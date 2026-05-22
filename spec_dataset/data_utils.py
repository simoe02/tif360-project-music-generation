import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torchaudio
import torch
import ast
import librosa
from pathlib import Path
from tqdm import tqdm

from specVAE.train_utils import VAEConfig

# Import BigVGAN and mel transform from cloned repo in local dir
# If not there run: git clone https://github.com/NVIDIA/BigVGAN.git
import sys
_BIGVGAN_DIR = Path(__file__).parent.parent / "BigVGAN"
if str(_BIGVGAN_DIR) not in sys.path:
    sys.path.insert(0, str(_BIGVGAN_DIR))
from meldataset import get_mel_spectrogram
from bigvgan import BigVGAN

# Constants from FMA Dataset
SAMPLING_RATE = 44100
TRACK_DURATION = 30        


def precompute_spectrograms(cfg: VAEConfig) -> None:
    """
    Precomputes spectrograms and stores in output_dir. Uses "get_mel_spectrogram" 
    from BigVGAN for optimal compatability with vocoder.
    """
    # TODO: Maybe add overlapping clips
    
    # Get params from BigVGAN model
    model = BigVGAN.from_pretrained(
        "nvidia/bigvgan_v2_24khz_100band_256x", use_cuda_kernel=False
    )
    h = model.h
    del model  # only needed for h; free the weights

    resampler = torchaudio.transforms.Resample(SAMPLING_RATE, h.sampling_rate)
    
    # Compute samples per clip that is divisible by 8, pad clip later
    samples_per_clip = cfg.clip_duration * h.sampling_rate
    samples_per_clip = ((samples_per_clip + h.hop_size - 1) // h.hop_size) * h.hop_size
    target_frames = ((samples_per_clip // h.hop_size) + 7) // 8 * 8
    samples_per_clip = target_frames * h.hop_size
    
    num_clips = TRACK_DURATION // cfg.clip_duration

    cfg.precomputed_dir.mkdir(parents=True, exist_ok=True)
    
    if cfg.use_small:
        audio_root = cfg.data_dir / "fma_small"
        paths = [path for path in audio_root.rglob("*") if path.is_file()]
    else:
        paths = find_tracks_from_genre(cfg.genres, fma_dir=cfg.data_dir, verify=False)

    skipped = 0
    saved = 0

    for path in tqdm(paths, desc="Precomputing"):
        # Verify
        try:
            waveform, sr = torchaudio.load(path)
        except Exception:
            skipped += 1
            continue
        
        # Stereo -> Mono
        waveform = waveform.mean(dim=0)
        
        # Make sure sr is correct (should always be)
        if sr != h.sampling_rate:
            waveform = resampler(waveform)

        # Make clips
        for clip_idx in range(num_clips):
            start = clip_idx * samples_per_clip
            clip = waveform[start : start + samples_per_clip]
            
            # Pad clip with silence to samples_per_clip
            if clip.shape[0] < samples_per_clip:
                clip = torch.nn.functional.pad(clip, (0, samples_per_clip - clip.shape[0]))
                
            # Clamp to aviod warning from get_mel_spectrogram
            clip = clip.clamp(-1.0, 1.0) 

            mel = get_mel_spectrogram(clip.unsqueeze(0), h).squeeze(0)  # (128, 432)

            out_path = cfg.precomputed_dir / f"{path.stem}_clip{clip_idx:02d}.pt"
            
            torch.save(mel, out_path)
            saved += 1

    print(f"Done. Skipped {skipped} corrupt files.")
    print(f"Saved {saved} clips to {cfg.precomputed_dir}")

def find_tracks_from_genre(
    genres: str | list[str], 
    fma_dir: Path = Path("data"), 
    verify: bool = True,
    use_small: bool = False
) -> list[Path]:
    """
    Finds tracks in given genre(s) and outputs list of paths to .mp3 file.
    """
    track_path = fma_dir / "fma_metadata" / "tracks.csv"
    genres_path = fma_dir / "fma_metadata" / "genres.csv"
    
    all_tracks = pd.read_csv(track_path, index_col=0, header=[0, 1])
    all_genres = pd.read_csv(genres_path, index_col=0)

    if isinstance(genres, str):
        genres = [genres]

    pattern = "|".join(genres)

    found_genres = all_genres[all_genres['title'].str.contains(pattern, case=False, na=False)]

    genre_ids = set(found_genres.index)

    matching_tracks = []

    for track_id, genre_str in all_tracks[('track', 'genres_all')].items():

        if pd.isna(genre_str):
            continue

        genre_list = ast.literal_eval(genre_str)

        if any(g in genre_ids for g in genre_list):
            matching_tracks.append(track_id)

    audio_root = fma_dir / "fma_medium" / "fma_medium"

    paths = []

    for track_id in matching_tracks:
        track_str = f"{track_id:06d}"
        subdir = track_str[:3]

        path = audio_root / subdir / f"{track_str}.mp3"

        if path.exists():
            paths.append(path)

    print(found_genres[['title']])
    print(f"Found {len(paths)} tracks for genres {genres} in fma_medium")

    if verify:
        paths = verify_paths(paths)
    
    return paths


def verify_paths(paths: list[Path]) -> list[Path]:
    """
    Verifies that .mp3-files in paths can be loaded. If not they are excluded.
    """
    good = []
    bad = []
 
    for path in tqdm(paths, desc="Verifying audio files"):
        try:
            torchaudio.load(path)
            good.append(path)
        except Exception:
            bad.append(path)
 
    if bad:
        print(f"Skipped {len(bad)} corrupt/unreadable files:")
        for p in bad:
            print(f"  {p}")
 
    print(f"Verified {len(good)} / {len(good) + len(bad)} files OK")
    return good

# Old code before using BigVGAN, not used anymore
def precompute_spectrograms_old(cfg: VAEConfig) -> None:
    """
    Precomputes spectrograms and stores in output_dir.
    """
    # TODO: Maybe add overlapping clips
    
    genres = cfg.genres
    clip_duration = cfg.clip_duration
    target_sr = cfg.target_sr
    n_fft = cfg.n_fft
    hop_length = cfg.hop_length
    n_mels = cfg.n_mels
    data_dir = cfg.data_dir
    output_dir = cfg.precomputed_dir
    
    
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        norm='slaney', # To be able to use griffin_lim
        mel_scale='slaney' # To be able to use griffin_lim
    )
    
    db_transform  = torchaudio.transforms.AmplitudeToDB()
    resampler = torchaudio.transforms.Resample(SAMPLING_RATE, target_sr)

    samples_per_clip = clip_duration * target_sr
    num_clips = TRACK_DURATION // clip_duration

    paths = find_tracks_from_genre(genres, fma_dir=data_dir, verify=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    skipped = 0

    for path in tqdm(paths, desc="Precomputing"):
        # Verify .mp3 files
        try:
            waveform, sr = torchaudio.load(path)
        except Exception:
            skipped += 1
            continue
        
        # Stereo -> Mono
        waveform = waveform.mean(dim=0)
        
        if sr != target_sr:
            waveform = resampler(waveform)

        for clip_idx in range(num_clips):
            start = clip_idx * samples_per_clip
            clip = waveform[start : start + samples_per_clip]

            # Pad clip if necessary
            if clip.shape[0] < samples_per_clip:
                padding = samples_per_clip - clip.shape[0]
                clip = torch.nn.functional.pad(clip, (0, padding))

            mel = mel_transform(clip)
            mel = mel.clamp(min=1e-9) # To avoid NaN (log(0) = inf)
            mel = db_transform(mel)

            mean = mel.mean()
            std = mel.std().clamp(min=1e-6) # To avoid NaN (1/0 = inf)
            mel = (mel - mean) / std

            # Named after the source file + clip index
            out_path = output_dir / f"{path.stem}_clip{clip_idx:02d}.pt"
            torch.save({"mel": mel, "mean": mean, "std": std}, out_path)

    print(f"Done. Skipped {skipped} corrupt files.")
    print(f"Saved {len(paths)-skipped} clips to {output_dir}")
    
    
def plot_spectogram(spec: torch.Tensor, cfg: VAEConfig) -> None:
    spec_np = spec.detach().squeeze().numpy()
    
    librosa.display.specshow(
        spec_np,
        sr=cfg.target_sr,
        hop_length=cfg.hop_length,
        x_axis="time",
        y_axis="mel",
        cmap="magma"
    )

    plt.colorbar()
    plt.title("Mel Spectrogram")
    plt.tight_layout()
    plt.show()
    
    
if __name__ == "__main__":
    cfg = VAEConfig(precomputed_dir=Path("precomputed"))
    precompute_spectrograms(cfg)
    
    # paths = find_tracks_from_genre("rock", verify=False)
    # print(paths[0])