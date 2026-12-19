# 🎵 AI Music Generator

An LSTM neural network trained on Bach chorales that composes new classical-style melodies. Generate music from a clean Streamlit interface, listen to it in the browser, and download it as MIDI or WAV.

> Developed as **Task 3** of the **CodeAlpha AI Internship**.

![Demo](screenshots/demo.png)

## ✨ Features

- Generates original melodies with a trained LSTM model
- Adjustable number of notes, creativity (temperature) and tempo
- Built-in audio player, no extra software needed
- Melody pitch graph and quick stats (notes, duration, note range)
- Download the result as **MIDI** or **WAV**
- Runs on a normal laptop CPU, no GPU needed

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Dataset | Bach chorales from the `music21` built-in corpus |
| Preprocessing | music21 |
| Model | 2-layer LSTM (PyTorch) |
| MIDI and audio | pretty_midi, SciPy |
| User Interface | Streamlit |

## 🧠 How It Works

```
Bach chorales → melody tokens → LSTM training → note-by-note generation → MIDI + WAV
```

1. **Data preparation (`prepare_data.py`):** 200 Bach chorales are loaded and transposed to C major / A minor. The soprano melody of each chorale is converted into tokens of the form `pitch|duration` (for example `64|1.0`). This gives about 9,700 tokens with 133 unique tokens.
2. **Training (`train.py`):** The model sees 16 tokens and learns to predict the next one. An embedding layer feeds a 2-layer LSTM (hidden size 256, dropout 0.3), trained with Adam for 40 epochs. 90% of the data is used for training and 10% for validation. The checkpoint with the lowest validation loss is saved to `model.pt`.
3. **Generation (`generate.py`):** Starting from a random Bach seed, the model predicts one token at a time. Temperature and top-k sampling control how creative the output is.
4. **Output:** Generated tokens are converted into a MIDI file and synthesized into WAV audio.

## 📁 Project Structure

```
CodeAlpha_MusicGeneration/
├── app.py               # Streamlit user interface
├── generate.py          # Music generation, MIDI and WAV export
├── train.py             # LSTM model and training loop
├── prepare_data.py      # Dataset loading and tokenization
├── model.pt             # Trained model checkpoint
├── data/
│   └── sequences.json   # Processed token sequences
├── .streamlit/
│   └── config.toml      # App theme
├── screenshots/         # Demo screenshot
├── requirements.txt
└── README.md
```

## 🚀 Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/triveni280905/CodeAlpha_MusicGeneration.git
cd CodeAlpha_MusicGeneration
```

**2. Create and activate a virtual environment (Python 3.12 recommended)**

```bash
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the app**

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. The trained model and processed data are included, so no training is needed.

### Optional: retrain the model

```bash
python prepare_data.py
python train.py
```

### Optional: generate music from the command line

```bash
python generate.py
```

The files are saved in the `output/` folder.

## 📊 Training Results

| Metric | Value |
|---|---|
| Training samples | 5,884 |
| Validation samples | 654 |
| Vocabulary size | 133 tokens |
| Best validation loss | 1.969 (epoch 11) |

After epoch 11 the validation loss started rising while the training loss kept falling (overfitting), so the checkpoint with the lowest validation loss is the one saved and used for generation.

## ⚠️ Limitations

- The model learns only single melody lines (soprano), not full harmony.
- The dataset is small (200 chorales), so the output is Bach-inspired but not perfect.
- Audio is produced with a simple synthesizer, so the piano sound is basic.

## 🔮 Future Improvements

- Train on more data and on full multi-voice chorales
- Add chords and harmony
- Use a Transformer model for longer, more structured music
- Use a soundfont for more realistic instrument sounds

## 👩‍💻 Author

**Triveni Pasupuleti**
AIML Student | CodeAlpha AI Intern
GitHub: [triveni280905](https://github.com/triveni280905)

## 🙏 Acknowledgements

- [CodeAlpha](https://www.codealpha.tech) for the internship opportunity
- [music21](https://web.mit.edu/music21/) for the Bach chorale corpus
- [PyTorch](https://pytorch.org), [pretty_midi](https://github.com/craffel/pretty-midi) and [Streamlit](https://streamlit.io)