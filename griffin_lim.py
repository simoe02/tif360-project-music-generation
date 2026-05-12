import torchaudio.transforms as T
import soundfile as sf
import torch

def mel_to_waveform(
    mel_spec: torch.Tensor, 
    mean: torch.Tensor | float, 
    std: torch.Tensor | float, 
    sample_rate: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
    save: bool = False
) -> torch.Tensor:
    
    inverse_mel = T.InverseMelScale(
        n_stft=n_fft//2+1,
        n_mels=n_mels,
        sample_rate=sample_rate,
        norm='slaney',
        mel_scale='slaney'
    )

    griffin_lim = T.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length
    )

    mel_denormalized = (mel_spec * std) + mean  # invert normalization

    # Convert dB back to linear amplitude
    mel_linear = 10 ** (mel_denormalized / 10)

    linear_spec_2 = inverse_mel(mel_linear)
    waveform = griffin_lim(linear_spec_2)
    
    if save:
        sf.write("waveform.wav", waveform, sample_rate)
        print("Saved waveform.wav")
    
    
    return waveform