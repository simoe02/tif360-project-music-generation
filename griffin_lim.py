import torchaudio.transforms as T
import soundfile as sf
from pathlib import Path
import torch

from train_utils import VAEConfig

def mel_to_waveform(
    mel_spec: torch.Tensor, 
    mean: torch.Tensor | float, 
    std: torch.Tensor | float, 
    cfg: VAEConfig = VAEConfig(),
    save: bool = False,
    save_dir: Path = Path("generated tracks")
) -> torch.Tensor:
    
    inverse_mel = T.InverseMelScale(
        n_stft=cfg.n_fft//2+1,
        n_mels=cfg.n_mels,
        sample_rate=cfg.target_sr,
        norm='slaney',
        mel_scale='slaney'
    )

    griffin_lim = T.GriffinLim(n_fft=cfg.n_fft, hop_length=cfg.hop_length)

    mel_denormalized = (mel_spec * std) + mean  # invert normalization

    # Convert dB back to linear amplitude
    mel_linear = 10 ** (mel_denormalized / 10)

    linear_spec_2 = inverse_mel(mel_linear)
    waveform = griffin_lim(linear_spec_2)
    
    if save:
        save_path = save_dir / "waveform.wav"
        sf.write(save_path, waveform, cfg.target_sr)
        print(f"Saved audio file at {save_path}")
    
    return waveform