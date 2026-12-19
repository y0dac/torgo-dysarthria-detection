"""
STAGE 2 - CLEANING THE AUDIO
In : one .wav file
Out: one clean speech signal

Phase 2 cleaning : trim silence -> normalise -> denoise
Phase 3 changes  : P = denoise_with_real_noise()   (better denoising)
                   S = swap_noise()                (extra training clips)
"""
import librosa
import noisereduce as nr
import numpy as np
from scipy.signal import wiener

from src.data import DATA_DIR, SAMPLE_RATE

MIN_SILENCE = int(0.25 * SAMPLE_RATE)     # 250 ms, same limit as Phase 2
TOP_DB = {"head": 35, "array": 25}        # trimming threshold, same as Phase 2
PROP_DECREASE = {"head": 0.75, "array": 0.8}
WIENER_SIZE = {"head": 29, "array": 15}

# To FIND background noise we use 25 dB for every clip. At 35 dB only 7% of the
# control clips have any silence (their recordings are noisier), and nearly all
# of those come from one person. At 25 dB all 15 people are covered.
NOISE_TOP_DB = 25


def load_speech_and_silence(file, mic):
    """Split a clip into the speech and the silence before/after it.
    Both are divided by the same number, so their relative loudness is kept."""
    audio, _ = librosa.load(DATA_DIR / file, sr=SAMPLE_RATE)
    _, (start, end) = librosa.effects.trim(audio, top_db=TOP_DB[mic])
    speech = audio[start:end]

    _, (start, end) = librosa.effects.trim(audio, top_db=NOISE_TOP_DB)
    silence = np.concatenate([audio[:start], audio[end:]])
    peak = np.max(np.abs(speech))
    return speech / peak, silence / peak


def background_level(file):
    """How loud is the background? The quietest 10% of the raw clip, in dB below
    its loudest moment. More negative = cleaner recording."""
    try:
        audio, _ = librosa.load(DATA_DIR / file, sr=SAMPLE_RATE)
        rms = librosa.feature.rms(y=audio, frame_length=400, hop_length=160)[0]
        loudness = 20 * np.log10(rms + 1e-9)
        return np.percentile(loudness, 10) - np.max(loudness)
    except Exception:
        return np.nan


# ---------------- Phase 2 denoising (baseline) ----------------
def microphone_specific_denoising(audio, mic):
    """Same as Phase 2. Note: with stationary=False the library IGNORES y_noise
    and guesses the noise from the speech itself."""
    noise_sample = audio[:int(0.5 * SAMPLE_RATE)]
    denoised = nr.reduce_noise(y=audio, sr=SAMPLE_RATE, y_noise=noise_sample,
                               prop_decrease=PROP_DECREASE[mic], stationary=False)
    return wiener(denoised, mysize=WIENER_SIZE[mic]).astype(np.float32)


# ---------------- P: real noise profile ----------------
def denoise_with_real_noise(audio, silence, mic):
    """Learn the noise from the clip's own silence, then subtract it."""
    if len(silence) < MIN_SILENCE:
        silence = quietest_part(audio)
    denoised = nr.reduce_noise(y=audio, sr=SAMPLE_RATE, y_noise=silence,
                               prop_decrease=PROP_DECREASE[mic], stationary=True)
    return wiener(denoised, mysize=WIENER_SIZE[mic]).astype(np.float32)


def quietest_part(audio, frame=512):
    """Backup noise sample: the quietest 10% of the clip."""
    n_frames = max(1, len(audio) // frame)
    frames = np.resize(audio, (n_frames, frame))
    loudness = np.sqrt(np.mean(frames ** 2, axis=1))
    n_keep = max(1, n_frames // 10)
    quiet = frames[np.argsort(loudness)[:n_keep]].flatten()
    return np.resize(quiet, max(len(quiet), MIN_SILENCE))   # repeat if too short


# ---------------- S: noise swap ----------------
def swap_noise(speech, silence, donor_silence, snr_db):
    """Add another person's background noise to this clip.
    The donor always comes from the OPPOSITE class, so the same noise is heard
    with both labels and stops being a clue."""
    speech_level = np.sqrt(np.mean(speech ** 2))
    donor_level = np.sqrt(np.mean(donor_silence ** 2)) + 1e-10
    gain = speech_level / donor_level / 10 ** (snr_db / 20)
    donor = donor_silence * gain
    noisy_speech = speech + np.resize(donor, len(speech))     # resize = repeat to fit
    noisy_silence = silence + np.resize(donor, len(silence))
    return noisy_speech / np.max(np.abs(noisy_speech)), noisy_silence
