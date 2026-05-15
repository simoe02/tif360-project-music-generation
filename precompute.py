from data_utils import precompute_spectrograms
from pathlib import Path

GENRES = ["classical", "instrumental"]
precompute_spectrograms(GENRES, clip_duration=5, target_sr=22050, output_dir=Path("precomputed"))