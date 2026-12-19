# train.py
# Purpose: LSTM model train chesi "next note" predict cheyyadam nerpistundi

import json
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------- Settings ----------
SEQ_LEN = 16      # model ki enni notes input ga istam
EPOCHS = 40       # dataset ni enni sarlu chaduvutundi
BATCH_SIZE = 64
LEARNING_RATE = 0.002
MODEL_FILE = "model.pt"

random.seed(42)
torch.manual_seed(42)

# ---------- 1. Data load ----------
with open("data/sequences.json") as f:
    pieces = json.load(f)["pieces"]

vocab = sorted({t for piece in pieces for t in piece})
tok2idx = {t: i for i, t in enumerate(vocab)}    # token -> number

# ---------- 2. Training samples (input: 16 notes, target: next note) ----------
samples = []
for piece in pieces:
    ids = [tok2idx[t] for t in piece]
    for i in range(len(ids) - SEQ_LEN):
        samples.append((ids[i:i + SEQ_LEN], ids[i + SEQ_LEN]))

random.shuffle(samples)
split = int(len(samples) * 0.9)                  # 90% train, 10% validation
train_s, val_s = samples[:split], samples[split:]


def to_loader(data, shuffle):
    X = torch.tensor([s[0] for s in data])
    y = torch.tensor([s[1] for s in data])
    return DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=shuffle)


train_loader = to_loader(train_s, True)
val_loader = to_loader(val_s, False)
print(f"Vocabulary: {len(vocab)} | Train samples: {len(train_s)} | Val samples: {len(val_s)}")


# ---------- 3. Model ----------
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=256, layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)      # token -> vector
        self.lstm = nn.LSTM(embed_dim, hidden_dim, layers,
                            batch_first=True, dropout=dropout)    # sequence nerchukuntundi
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)               # next token scores

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        return self.fc(self.dropout(out[:, -1, :]))               # last step output


if __name__ == "__main__":
    model = MusicLSTM(len(vocab))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val = float("inf")

    # ---------- 4. Training loop ----------
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0
        for X, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(X)
        train_loss = total / len(train_s)

        # Validation (model ki kotta data meeda ela undo check)
        model.eval()
        v_total, correct = 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                out = model(X)
                v_total += loss_fn(out, y).item() * len(X)
                correct += (out.argmax(1) == y).sum().item()
        val_loss = v_total / len(val_s)
        val_acc = correct / len(val_s) * 100

        print(f"Epoch {epoch:2d}/{EPOCHS} | train loss {train_loss:.3f} | "
              f"val loss {val_loss:.3f} | val acc {val_acc:.1f}%")

        # Best model ni save chestam
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "vocab": vocab,
                        "seq_len": SEQ_LEN}, MODEL_FILE)

    print(f"\nTraining done. Best val loss: {best_val:.3f}. Saved to {MODEL_FILE}")