import sys
import torch
import soundfile as sf
from pathlib import Path

import torchaudio.transforms as T
from train_utils import TrainConfig

class BigVGANVocoder:
    """
    HiFi-GAN-family neural vocoder trained on diverse audio including music.
    Wraps nvidia/bigvgan_v2_44khz_128band_512x.
    """
    def __init__(self, device: torch.device | str = "cpu") -> None:
        
        # Import BigVGAN model
        _BIGVGAN_DIR = Path(__file__).parent / "BigVGAN"
        if str(_BIGVGAN_DIR) not in sys.path:
            sys.path.insert(0, str(_BIGVGAN_DIR))
        from bigvgan import BigVGAN

        self.model = BigVGAN.from_pretrained(
            "nvidia/bigvgan_v2_44khz_128band_512x",
            use_cuda_kernel=False,  # set True only if you compiled their CUDA kernels
        )
        self.model.remove_weight_norm()  # important — speeds up inference and matches training
        self.model.eval()
        self.model.to(device)
        self.device = device

        # BigVGAN params (from nvidia/bigvgan_v2_44khz_128band_512x)
        self.sample_rate = 44100
        self.n_fft       = 2048
        self.hop_length  = 512
        self.win_length  = 2048
        self.n_mels      = 128

    @torch.no_grad()
    def __call__(self, log_mel: torch.Tensor) -> torch.Tensor:
        """
        log_mel: (n_mels, T) or (B, n_mels, T), natural-log amplitude mel
        returns: (T_audio,) or (B, T_audio) waveform at 44100 Hz, in [-1, 1]
        """
        single = log_mel.dim() == 2
        if single:
            log_mel = log_mel.unsqueeze(0)
        log_mel = log_mel.to(self.device)

        wav = self.model(log_mel)        # (B, 1, T_audio)
        wav = wav.squeeze(1).cpu()       # (B, T_audio)
        return wav.squeeze(0) if single else wav

    def save(self, wav: torch.Tensor, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wav.numpy(), self.sample_rate)
        print(f"Saved {path}")
        
    @staticmethod
    def denormalize(mel_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """
        Denormalizes mel spectrogram before passing to vocoder.
        """
        return mel_norm * std + mean


# Old vocoder, not that great
def mel_to_waveform(
    mel_spec: torch.Tensor, 
    mean: torch.Tensor | float, 
    std: torch.Tensor | float, 
    cfg: TrainConfig = TrainConfig(),
    save: bool = False,
    save_dir: Path = Path("generated_tracks")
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
        sf.write("waveform.wav", waveform, cfg.target_sr)
        print(f"Saved audio file at {"waveform.wav"}")
    
    return waveform