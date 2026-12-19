# generate.py
# Purpose: trained model tho kotta music generate chesi .mid and .wav save chestundi

import json
import os
import random

import numpy as np
import pretty_midi
import torch
import torch.nn as nn
from scipy.io import wavfile

MODEL_FILE = "model.pt"
OUTPUT_DIR = "output"


# ---------- Model (train.py lo unna class same) ----------
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=256, layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, layers,
                            batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        return self.fc(self.dropout(out[:, -1, :]))


def load_model():
    ckpt = torch.load(MODEL_FILE, map_location="cpu")
    vocab, seq_len = ckpt["vocab"], ckpt["seq_len"]
    model = MusicLSTM(len(vocab))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, vocab, seq_len


def generate_tokens(model, vocab, seq_len, num_notes=64, temperature=0.9, top_k=8):
    """Model tho num_notes tokens generate chestundi."""
    tok2idx = {t: i for i, t in enumerate(vocab)}

    # Seed: random Bach melody nundi modati 16 notes
    with open("data/sequences.json") as f:
        pieces = json.load(f)["pieces"]
    seed_piece = random.choice(pieces)
    window = [tok2idx[t] for t in seed_piece[:seq_len]]

    result = []
    for _ in range(num_notes):
        x = torch.tensor([window])
        with torch.no_grad():
            logits = model(x)[0] / temperature          # temperature: takkuva = safe, ekkuva = creative
        top_vals, top_idx = torch.topk(logits, top_k)   # top-k options lo nundi matrame choose
        probs = torch.softmax(top_vals, dim=0)
        choice = top_idx[torch.multinomial(probs, 1)].item()

        result.append(vocab[choice])
        window = window[1:] + [choice]                  # window slide
    return result


def tokens_to_midi(tokens, tempo=100):
    """Tokens ("64|1.0") ni MIDI object ga marchutundi."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    piano = pretty_midi.Instrument(program=0)           # 0 = Acoustic Grand Piano
    sec_per_beat = 60.0 / tempo

    t = 0.0
    for tok in tokens:
        pitch, dur = tok.split("|")
        length = float(dur) * sec_per_beat
        piano.notes.append(pretty_midi.Note(velocity=90, pitch=int(pitch),
                                            start=t, end=t + length))
        t += length
    pm.instruments.append(piano)
    return pm


def save_wav(pm, path, fs=22050):
    """MIDI nundi simple audio (.wav) create chestundi."""
    audio = pm.synthesize(fs=fs)
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.8
    wavfile.write(path, fs, (audio * 32767).astype(np.int16))


def generate_music(num_notes=64, temperature=0.9, tempo=100):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model, vocab, seq_len = load_model()
    tokens = generate_tokens(model, vocab, seq_len, num_notes, temperature)
    pm = tokens_to_midi(tokens, tempo)

    midi_path = os.path.join(OUTPUT_DIR, "generated.mid")
    wav_path = os.path.join(OUTPUT_DIR, "generated.wav")
    pm.write(midi_path)
    save_wav(pm, wav_path)
    return midi_path, wav_path, tokens, pm.get_end_time()


if __name__ == "__main__":
    midi_path, wav_path, tokens, seconds = generate_music()
    print("Generated notes :", len(tokens))
    print("Duration        :", round(seconds, 1), "seconds")
    print("First 8 tokens  :", tokens[:8])
    print("MIDI saved      :", midi_path)
    print("Audio saved     :", wav_path)