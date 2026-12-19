# app.py
# Purpose: Streamlit UI for AI Music Generation (LSTM) - styled version

import pandas as pd
import streamlit as st

from generate import generate_music

st.set_page_config(page_title="AI Music Generator", page_icon="🎵", layout="wide")

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi_number):
    """60 -> C4, 67 -> G4"""
    return f"{NOTE_NAMES[midi_number % 12]}{midi_number // 12 - 1}"


# ---------- Custom CSS ----------
CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 1100px;}

.stApp {
    background: radial-gradient(circle at 15% 10%, #2a1458 0%, #0f0a1f 45%, #07101f 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1b1038, #0f0a1f);
    border-right: 1px solid rgba(168, 85, 247, 0.25);
}

/* Hero */
.hero {
    display: flex; justify-content: space-between; align-items: center; gap: 30px;
    padding: 36px 40px; margin-bottom: 26px; border-radius: 26px;
    background: linear-gradient(135deg, rgba(124,58,237,.35), rgba(192,38,211,.18));
    border: 1px solid rgba(192, 132, 252, 0.35);
    box-shadow: 0 20px 60px rgba(124, 58, 237, 0.25);
}
.badge {
    display: inline-block; padding: 5px 14px; border-radius: 999px; font-size: 13px;
    background: rgba(255,255,255,.12); color: #e9d5ff; margin-bottom: 14px;
}
.hero h1 {
    font-size: 46px; margin: 0 0 8px 0; font-weight: 800;
    background: linear-gradient(90deg, #ffffff, #e879f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p {color: #d8c7f5; font-size: 17px; margin: 0 0 16px 0; max-width: 520px;}
.chips span {
    display: inline-block; margin: 0 8px 8px 0; padding: 6px 14px; border-radius: 12px;
    background: rgba(255,255,255,.08); color: #f3e8ff; font-size: 14px;
    border: 1px solid rgba(255,255,255,.12);
}

/* Equalizer animation */
.eq {display: flex; gap: 5px; align-items: flex-end; height: 70px;}
.eq span {
    width: 7px; height: 10px; border-radius: 4px;
    background: linear-gradient(180deg, #f0abfc, #7c3aed);
    animation: bounce 1.1s ease-in-out infinite;
}
@keyframes bounce {0%, 100% {height: 10px;} 50% {height: 66px;}}

/* Stat boxes */
.stats {display: flex; gap: 16px; margin: 8px 0 18px 0;}
.stat {
    flex: 1; padding: 16px 18px; border-radius: 16px;
    background: rgba(168, 85, 247, 0.12); border: 1px solid rgba(192,132,252,.35);
}
.stat .label {color: #c4b5fd; font-size: 13px; letter-spacing: .5px;}
.stat .value {color: #ffffff; font-size: 26px; font-weight: 700;}

/* Empty state */
.empty {
    text-align: center; padding: 50px 20px; border-radius: 22px;
    background: rgba(255,255,255,.04); border: 1px dashed rgba(192,132,252,.45);
    color: #d8c7f5; font-size: 18px;
}
.empty .big {font-size: 54px; margin-bottom: 10px;}

/* Cards (bordered containers) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,.04); border-radius: 20px;
    border: 1px solid rgba(192,132,252,.28);
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #7c3aed, #c026d3); color: white; border: none;
    border-radius: 14px; padding: 0.7rem 1rem; font-weight: 600; transition: .2s;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 10px 25px rgba(192,38,211,.45); color: white;
}
h3 {color: #f5d0fe !important;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------- Hero ----------
bars = "".join(f'<span style="animation-delay:{i * 0.12:.2f}s"></span>' for i in range(14))
HERO = """
<div class="hero">
<div>
<div class="badge">✨ AI Composer</div>
<h1>AI Music Generator</h1>
<p>Create original classical-style melodies in seconds. Pick your settings, press generate, and listen.</p>
<div class="chips"><span>🎹 Piano</span><span>🎼 Classical style</span><span>⬇ MIDI & WAV download</span></div>
</div>
<div class="eq">BARS</div>
</div>
""".replace("BARS", bars)
st.markdown(HERO, unsafe_allow_html=True)

# ---------- Sidebar ----------
st.sidebar.markdown("## 🎛️ Studio Controls")
num_notes = st.sidebar.slider("Number of notes", 32, 128, 64, 8)
temperature = st.sidebar.slider(
    "Creativity (temperature)", 0.5, 1.3, 0.9, 0.1,
    help="Low = safe and repetitive, High = more creative but random",
)
tempo = st.sidebar.slider("Tempo (BPM)", 60, 140, 100, 10)
generate = st.sidebar.button("🎼 Generate Music", width="stretch")


# ---------- Generate ----------
if generate:
    with st.spinner("🎹 Composing your music..."):
        midi_path, wav_path, tokens, seconds = generate_music(num_notes, temperature, tempo)
        with open(wav_path, "rb") as f:
            wav_bytes = f.read()
        with open(midi_path, "rb") as f:
            midi_bytes = f.read()
        st.session_state.result = {
            "tokens": tokens, "seconds": seconds,
            "wav": wav_bytes, "midi": midi_bytes,
        }

# ---------- Result ----------
result = st.session_state.get("result")

if result is None:
    st.markdown(
        """
<div class="empty">
<div class="big">🎶</div>
Set your options in the sidebar and press <b>Generate Music</b> to compose a new melody.
</div>
""",
        unsafe_allow_html=True,
    )
else:
    pitches = [int(t.split("|")[0]) for t in result["tokens"]]
    stats = f"""
<div class="stats">
<div class="stat"><div class="label">NOTES</div><div class="value">{len(pitches)}</div></div>
<div class="stat"><div class="label">DURATION</div><div class="value">{result['seconds']:.1f} s</div></div>
<div class="stat"><div class="label">NOTE RANGE</div><div class="value">{note_name(min(pitches))} – {note_name(max(pitches))}</div></div>
</div>
"""
    with st.container(border=True):
        st.markdown("### ▶ Your Composition")
        st.markdown(stats, unsafe_allow_html=True)
        st.audio(result["wav"], format="audio/wav")

    with st.container(border=True):
        st.markdown("### 📈 Melody Shape")
        st.area_chart(pd.DataFrame({"Pitch (MIDI note number)": pitches}),
                      color="#c084fc", height=230)

    d1, d2 = st.columns(2)
    d1.download_button("⬇ Download MIDI", result["midi"],
                       file_name="generated_music.mid", mime="audio/midi", width="stretch")
    d2.download_button("⬇ Download WAV", result["wav"],
                       file_name="generated_music.wav", mime="audio/wav", width="stretch")

# ---------- Tips ----------
with st.expander("💡 Tips"):
    st.markdown(
        """
- **Creativity** low unte melody smooth ga, repeat avthundi. High unte more adventurous ga untundi.
- **Tempo** ekkuva unte music fast ga untundi.
- Prathi sari **Generate** nokkinappudu kotta melody vasthundi.
- MIDI file ni music software lo open chesi edit cheyyochu.
"""
    )