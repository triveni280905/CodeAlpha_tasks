# prepare_data.py
# Purpose: Bach chorales load chesi, melody notes ni tokens (pitch|duration) ga marchi save chestundi

import json
import os

from music21 import corpus, interval, pitch

NUM_PIECES = 200          # enni chorales vaadali
OUTPUT_FILE = "data/sequences.json"


def extract_melody(score):
    """Oka chorale nundi soprano (top) melody ni tokens ga teesukuntundi."""

    # 1. Key (C major / A minor ki) transpose, so model ki nerchukodam easy avthundi
    key = score.analyze("key")
    target_tonic = "C" if key.mode == "major" else "A"
    shift = interval.Interval(key.tonic, pitch.Pitch(target_tonic))
    score = score.transpose(shift)

    # 2. Soprano part (modati part) teesukuntam
    soprano = score.parts[0]

    tokens = []
    for element in soprano.flatten().notes:
        # Chord ayite, highest note matrame
        p = element.pitches[-1] if element.isChord else element.pitch

        # Duration ni 0.5 steps ki round chestam (min 0.5, max 4)
        dur = round(float(element.quarterLength) * 2) / 2
        dur = min(max(dur, 0.5), 4.0)

        tokens.append(f"{p.midi}|{dur}")   # example: "64|1.0"
    return tokens


def main():
    os.makedirs("data", exist_ok=True)
    pieces = []

    print("Loading Bach chorales (modati sari konchem time padutundi)...")
    for i, score in enumerate(corpus.chorales.Iterator(1, NUM_PIECES), start=1):
        try:
            tokens = extract_melody(score)
            if len(tokens) > 20:               # chala chinna pieces skip
                pieces.append(tokens)
        except Exception as e:
            print(f"  Skipped piece {i}: {e}")

        if i % 20 == 0:
            print(f"  Processed {i} chorales...")

    # Vocabulary (unique tokens) count
    all_tokens = [t for piece in pieces for t in piece]
    vocab = sorted(set(all_tokens))

    with open(OUTPUT_FILE, "w") as f:
        json.dump({"pieces": pieces}, f)

    print("\nDONE")
    print("Pieces saved   :", len(pieces))
    print("Total tokens   :", len(all_tokens))
    print("Unique tokens  :", len(vocab))
    print("Example tokens :", pieces[0][:10])


if __name__ == "__main__":
    main()