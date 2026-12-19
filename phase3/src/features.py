"""
STAGE 3 - FEATURES
In : one clean speech signal
Out: 137 numbers from Phase 2 + 8 timing/voice numbers (T, new in Phase 3)

build_feature_table() runs this on every clip and saves the result as a CSV.
"""
import librosa
import numpy as np
import pandas as pd
import parselmouth
from joblib import Parallel, delayed
from parselmouth.praat import call
from scipy.signal import find_peaks

from src.audio import (MIN_SILENCE, background_level, denoise_with_real_noise,
                       load_speech_and_silence, microphone_specific_denoising, swap_noise)
from src.data import MIC, RANDOM_STATE, SAMPLE_RATE

N_MFCC = 13
PHASE2_FEATURES = [f"feat_{i:03d}" for i in range(137)]
TIMING_FEATURES = ["pause_rate", "pause_length", "syllable_rate", "articulation_rate",
                   "hnr", "cpps", "loudness_modulation", "pitch_variation"]


# ================= Phase 2 features (unchanged) =================
def mean_and_std(values):
    """Clips have different lengths; mean and std give a fixed number of values."""
    return [np.mean(values, axis=1), np.std(values, axis=1)]


def extract_f0_features(audio, sr):
    """Pitch: mean, std, range and share of unvoiced frames."""
    if len(audio) < sr * 0.1:
        return np.zeros(4)
    f0, voiced, _ = librosa.pyin(audio, fmin=librosa.note_to_hz("C2"),
                                 fmax=librosa.note_to_hz("C7"), sr=sr)
    unvoiced_ratio = 1.0 - np.mean(voiced)
    f0 = f0[voiced]
    if len(f0) == 0:
        return np.array([0, 0, 0, unvoiced_ratio])
    return np.array([np.mean(f0), np.std(f0), np.max(f0) - np.min(f0), unvoiced_ratio])


def extract_jitter_shimmer(audio, sr):
    """Voice stability: wobble in pitch (jitter) and in loudness (shimmer)."""
    sound = parselmouth.Sound(audio, sampling_frequency=sr)
    points = call([sound, sound.to_pitch()], "To PointProcess (cc)")
    jitter = [call(points, f"Get jitter ({kind})", 0, 0, 0.0001, 0.02, 1.3)
              for kind in ["local", "rap"]]
    shimmer = [call([sound, points], f"Get shimmer ({kind})", 0, 0, 0.0001, 0.02, 1.3, 1.6)
               for kind in ["local", "apq3", "apq5"]]
    return np.nan_to_num(np.array(jitter + shimmer))


def extract_speech_rate(audio):
    """Share of voiced frames (loud enough + low zero-crossing rate)."""
    rms = librosa.feature.rms(y=audio, frame_length=512, hop_length=256)[0]
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=512, hop_length=256)[0]
    threshold = 0.01 * np.max(rms) if np.max(rms) > 0 else 1e-6
    voiced_ratio = np.mean((rms > threshold) & (zcr < 0.1))
    return np.array([voiced_ratio, 1.0 - voiced_ratio])


def extract_advanced_features(audio, sr=SAMPLE_RATE):
    """The 137 Phase 2 features, in the same order."""
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    parts = []
    parts += mean_and_std(mfccs)                                             # 26
    parts += mean_and_std(librosa.feature.delta(mfccs))                      # 26
    parts += mean_and_std(librosa.feature.delta(mfccs, order=2))             # 26
    parts += mean_and_std(librosa.feature.zero_crossing_rate(audio))         # 2
    parts += mean_and_std(librosa.feature.rms(y=audio))                      # 2
    parts += mean_and_std(librosa.feature.spectral_centroid(y=audio, sr=sr))   # 2
    parts += mean_and_std(librosa.feature.spectral_bandwidth(y=audio, sr=sr))  # 2
    parts += mean_and_std(librosa.feature.spectral_rolloff(y=audio, sr=sr))    # 2
    parts += mean_and_std(librosa.feature.spectral_contrast(y=audio, sr=sr))   # 14
    parts += mean_and_std(librosa.feature.chroma_stft(y=audio, sr=sr))         # 24
    parts.append(extract_f0_features(audio, sr))                             # 4
    parts.append(extract_jitter_shimmer(audio, sr))                          # 5
    parts.append(extract_speech_rate(audio))                                 # 2
    return np.concatenate(parts)


# ================= T: timing and voice features (new) =================
def timing_features(audio, sr=SAMPLE_RATE):
    """8 numbers about HOW the person speaks: pauses, speed, voice quality."""
    sound = parselmouth.Sound(audio, sampling_frequency=sr)
    return np.array(pause_and_speed(audio, sr) + voice_quality(sound)
                    + [loudness_modulation(audio, sr), pitch_variation(sound)])


def loudness_curve(audio, sr):
    """Loudness in dB every 10 ms, compared with the loudest moment (0 dB)."""
    rms = librosa.feature.rms(y=audio, frame_length=400, hop_length=sr // 100)[0]
    return librosa.amplitude_to_db(rms, ref=np.max)


def pause_and_speed(audio, sr):
    loudness = loudness_curve(audio, sr)
    duration = len(audio) / sr

    # A pause = at least 150 ms that is 25 dB quieter than the loudest moment
    pauses, run = [], 0
    for is_quiet in np.append(loudness < -25, False):
        if is_quiet:
            run += 1
        else:
            if run >= 15:
                pauses.append(run / 100)
            run = 0

    # Every clear loudness peak counts as one syllable
    syllables, _ = find_peaks(loudness, height=-25, prominence=3, distance=10)
    speaking_time = max(duration - sum(pauses), 0.1)
    return [len(pauses) / duration,                       # pauses per second
            np.mean(pauses) if pauses else 0.0,           # average pause length
            len(syllables) / duration,                    # syllables per second
            len(syllables) / speaking_time]               # same, without the pauses


def voice_quality(sound):
    """HNR and CPPS: both are high for a clear voice, low for a hoarse or breathy one."""
    harmonicity = sound.to_harmonicity()
    voiced = harmonicity.values[harmonicity.values > -200]   # -200 = no voice found
    hnr = np.mean(voiced) if len(voiced) else 0.0
    cepstrogram = call(sound, "To PowerCepstrogram", 60, 0.002, 5000, 50)
    cpps = call(cepstrogram, "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05,
                "Parabolic", 0.001, 0, "Straight", "Robust")
    return [hnr, cpps]


def loudness_modulation(audio, sr):
    """Share of loudness changes at 2-8 Hz, the normal syllable rhythm."""
    loudness = loudness_curve(audio, sr)
    power = np.abs(np.fft.rfft(loudness - np.mean(loudness))) ** 2
    freqs = np.fft.rfftfreq(len(loudness), d=0.01)
    rhythm = (freqs >= 2) & (freqs <= 8)
    return power[rhythm].sum() / (power.sum() + 1e-10)


def pitch_variation(sound):
    """Pitch spread in semitones, so high and low voices are comparable."""
    f0 = sound.to_pitch().selected_array["frequency"]
    f0 = f0[f0 > 0]
    return np.std(12 * np.log2(f0)) if len(f0) > 1 else 0.0


# ================= Run on the whole dataset =================
def choose_noise_donors(meta):
    """For each clip: a random clip from the opposite class, and a random SNR."""
    rng = np.random.default_rng(RANDOM_STATE)
    has_silence = meta[meta["silence_samples"] >= MIN_SILENCE]
    donors = {label: has_silence[has_silence["label"] != label] for label in [0, 1]}
    picks = [donors[label].iloc[rng.integers(len(donors[label]))] for label in meta["label"]]
    meta = meta.copy()
    meta["donor_file"] = [d["file"] for d in picks]
    meta["donor_speaker_id"] = [d["speaker_id"] for d in picks]
    meta["donor_person"] = [d["person"] for d in picks]
    meta["snr_db"] = rng.uniform(5, 20, len(meta))
    return meta


def measure_silence(meta, mic=MIC):
    """Add the length of each clip's silence. Unreadable or empty clips are dropped."""
    def silence_length(file):
        try:
            return len(load_speech_and_silence(file, mic)[1])
        except Exception:
            return -1
    meta = meta.copy()
    meta["silence_samples"] = Parallel(n_jobs=-1)(delayed(silence_length)(f) for f in meta["file"])
    return meta[meta["silence_samples"] >= 0].reset_index(drop=True)


def build_background_table(meta, save_to):
    """Background level of every clip (used only for the analysis, not for training)."""
    if not save_to.exists():
        table = meta[["file", "person", "label"]].copy()
        table["background_db"] = Parallel(n_jobs=-1)(
            delayed(background_level)(file) for file in meta["file"])
        table.to_csv(save_to, index=False)
    return pd.read_csv(save_to)


def features_for_clip(row, real_noise, swap, part, mic):
    """part = "speech" (normal use) or "silence" (for the silence test)."""
    try:
        speech, silence = load_speech_and_silence(row["file"], mic)
        if swap:
            _, donor = load_speech_and_silence(row["donor_file"], mic)
            speech, silence = swap_noise(speech, silence, donor, row["snr_db"])
        audio = speech
        if part == "silence":
            audio = silence / np.max(np.abs(silence))

        if real_noise is True:
            audio = denoise_with_real_noise(audio, silence, mic)      # P
        elif real_noise is False:
            audio = microphone_specific_denoising(audio, mic)         # Phase 2
        # real_noise=None means no denoising at all

        values = np.concatenate([extract_advanced_features(audio), timing_features(audio)])
        numbers = dict(zip(PHASE2_FEATURES + TIMING_FEATURES, np.nan_to_num(values)))
        return {**row, **numbers}
    except Exception:
        return None      # clip too short for the delta features, as in Phase 2


def build_feature_table(meta, save_to, real_noise, swap=False, part="speech", mic=MIC):
    """Extract features for all clips in parallel. Reuses the CSV if it exists."""
    if save_to.exists():
        return pd.read_csv(save_to)
    if part == "silence":
        meta = meta[meta["silence_samples"] >= MIN_SILENCE]
    rows = meta.to_dict("records")
    results = Parallel(n_jobs=-1, verbose=1)(
        delayed(features_for_clip)(row, real_noise, swap, part, mic) for row in rows)
    table = pd.DataFrame([r for r in results if r is not None])
    print(f"{save_to.name}: {len(table)} clips, {len(rows) - len(table)} skipped")
    table.to_csv(save_to, index=False)
    return pd.read_csv(save_to)
