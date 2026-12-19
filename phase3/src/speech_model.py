"""
SECOND IMPROVEMENT - PRETRAINED SPEECH MODEL
In : the same clips as before
Out: for each clip, W = hidden layers of wav2vec2 and C = how clear the speech is to it
"""
import numpy as np
import torch
from transformers import Wav2Vec2ForCTC

from src.audio import load_speech_and_silence, swap_noise
from src.data import MIC, SAMPLE_RATE

MODEL_NAME = "facebook/wav2vec2-base-960h"
LAYERS = [3, 6, 9, 12]
MAX_SECONDS = 20
CLARITY = ["confidence", "letter_confidence", "uncertainty", "silent_share", "letters_per_second"]


def get_audio(row, kind):
    """kind = "speech", "swapped" (other class's noise added) or "silence"."""
    speech, silence = load_speech_and_silence(row["file"], MIC)
    if kind == "swapped":
        _, donor = load_speech_and_silence(row["donor_file"], MIC)
        speech, silence = swap_noise(speech, silence, donor, row["snr_db"])
    audio = silence if kind == "silence" else speech
    audio = audio[:MAX_SECONDS * SAMPLE_RATE]
    return (audio - audio.mean()) / (audio.std() + 1e-7)      # what wav2vec2 expects


def clarity_scores(logits, seconds):
    """A recogniser trained on healthy speech is less sure about slurred speech."""
    probs = torch.softmax(logits, dim=-1)
    best, letter = probs.max(dim=-1)
    is_letter = letter > 4                                     # 0 = blank, 1-4 = special symbols
    entropy = -(probs * torch.log(probs + 1e-9)).sum(dim=-1)
    changes = torch.cat([torch.tensor([True]), letter[1:] != letter[:-1]])
    letter_conf = best[is_letter].mean().item() if is_letter.any() else 0.0
    return [best.mean().item(), letter_conf, entropy.mean().item(),
            1 - is_letter.float().mean().item(), (is_letter & changes).sum().item() / seconds]


def extract(rows, kind, device="mps"):
    """Returns W (clips x layers x 768), C (clips x 5) and the rows that worked."""
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME).eval().to(device)
    W, C, kept = [], [], []
    for row in rows:
        try:
            audio = get_audio(row, kind)
            with torch.no_grad():
                out = model(torch.tensor(audio, dtype=torch.float32, device=device)[None],
                            output_hidden_states=True)
            layers = torch.stack([out.hidden_states[i][0].mean(dim=0) for i in LAYERS])
            scores = clarity_scores(out.logits[0].float().cpu(), len(audio) / SAMPLE_RATE)
        except (ValueError, RuntimeError) as error:            # clip too short
            print("skipped", row["file"], str(error)[:60])
            continue
        W.append(layers.float().cpu().numpy().astype(np.float32))
        C.append(scores)
        kept.append(row)
    return np.stack(W), np.array(C, dtype=np.float32), kept
