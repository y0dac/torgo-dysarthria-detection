"""
THE PAPER'S METHODS (Schu et al. 2023, Section 3.2)
In : the same clips as our models
Out: the feature sets used by four of the paper's classifiers
"""
import numpy as np
import opensmile
import torch
from scipy.signal import stft
from scipy.stats import kurtosis, skew
from transformers import Wav2Vec2Model, WavLMModel

from src.data import SAMPLE_RATE
from src.speech_model import LAYERS, get_audio

COMPARE = opensmile.FeatureSet.ComParE_2016


def handmade_features(row, kind):
    """openSMILE (6373), MFCCs (48) and sparsity (129) for one clip."""
    audio = get_audio(row, kind)
    audio = audio / np.max(np.abs(audio))
    whole = opensmile.Smile(COMPARE, opensmile.FeatureLevel.Functionals)
    frames = opensmile.Smile(COMPARE, opensmile.FeatureLevel.LowLevelDescriptors)
    table = frames.process_signal(audio, SAMPLE_RATE)
    mfcc = table[[f"mfcc_sma[{i}]" for i in range(1, 13)]].to_numpy()
    return (np.nan_to_num(whole.process_signal(audio, SAMPLE_RATE).to_numpy()[0]).astype(np.float32),
            np.nan_to_num(np.concatenate([mfcc.mean(0), mfcc.var(0), skew(mfcc), kurtosis(mfcc)])).astype(np.float32),
            sparsity(audio))


def sparsity(audio):
    """Shape of a Chi distribution per frequency bin. If X is Chi, X^2 is Gamma,
    and the Gamma shape has a well-known closed-form estimate (Minka)."""
    _, _, spectrum = stft(audio, SAMPLE_RATE, window="hamming", nperseg=256, noverlap=128)
    power = np.abs(spectrum) ** 2 + 1e-10
    s = np.log(power.mean(axis=1)) - np.log(power).mean(axis=1) + 1e-10
    return ((3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)).astype(np.float32)


def wav2vec2_embeddings(rows, kind, device="mps"):
    """Last layer averaged over time, model frozen."""
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").eval().to(device)
    out = []
    for row in rows:
        audio = torch.tensor(get_audio(row, kind), dtype=torch.float32, device=device)[None]
        with torch.no_grad():
            out.append(model(audio).last_hidden_state[0].mean(dim=0).cpu().numpy())
    return np.stack(out)


def wavlm_embeddings(rows, kind, device="mps"):
    """Mean and SD over time of four WavLM layers (clips x 4 x 1536), model frozen."""
    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval().to(device)
    out = []
    for row in rows:
        audio = torch.tensor(get_audio(row, kind), dtype=torch.float32, device=device)[None]
        with torch.no_grad():
            hidden = model(audio, output_hidden_states=True).hidden_states
        layers = [torch.cat([hidden[i][0].mean(dim=0), hidden[i][0].std(dim=0)]) for i in LAYERS]
        out.append(torch.stack(layers).cpu().numpy())
    return np.stack(out)
