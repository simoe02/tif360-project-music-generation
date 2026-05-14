import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import numpy as np
import librosa
import ast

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