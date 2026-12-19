# app.py
# Purpose: Streamlit UI for Real-Time Object Detection and Tracking

import tempfile
import time

import cv2
import streamlit as st

from tracking_engine import ObjectTracker

# ---------- Page setup ----------
st.set_page_config(page_title="Object Detection & Tracking", page_icon="🎯", layout="wide")

st.markdown(
    """
    <style>
    .main-title {font-size: 2.2rem; font-weight: 700; color: #4F8BF9; margin-bottom: 0;}
    .sub-title {color: #8A94A6; margin-top: 0; margin-bottom: 1.2rem;}
    div[data-testid="stMetric"] {
        background: rgba(79, 139, 249, 0.10);
        border: 1px solid rgba(79, 139, 249, 0.35);
        border-radius: 12px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-title">🎯 Real-Time Object Detection & Tracking</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">YOLO + Deep SORT + OpenCV | CodeAlpha AI Internship - Task 4</p>',
    unsafe_allow_html=True,
)


# ---------- Load model once (cache) ----------
@st.cache_resource
def load_tracker():
    return ObjectTracker(conf=0.4)


tracker = load_tracker()

if "running" not in st.session_state:
    st.session_state.running = False

# ---------- Sidebar controls ----------
st.sidebar.header("⚙️ Controls")
source = st.sidebar.radio("Video source", ["Webcam", "Upload Video"])
conf = st.sidebar.slider("Confidence threshold", 0.10, 0.90, 0.40, 0.05)

uploaded = None
if source == "Upload Video":
    uploaded = st.sidebar.file_uploader("Choose a video", type=["mp4", "avi", "mov", "mkv"])

col_a, col_b = st.sidebar.columns(2)
start = col_a.button("▶ Start", type="primary", use_container_width=True)
stop = col_b.button("⏹ Stop", use_container_width=True)

if start:
    st.session_state.running = True
if stop:
    st.session_state.running = False

# ---------- Main layout ----------
m1, m2, m3 = st.columns(3)
count_box = m1.empty()
fps_box = m2.empty()
status_box = m3.empty()
video_area = st.empty()

count_box.metric("Objects detected", 0)
fps_box.metric("FPS", 0)
status_box.metric("Status", "Running" if st.session_state.running else "Stopped")

# ---------- Detection loop ----------
if st.session_state.running:
    # Video source open
    if source == "Webcam":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        if uploaded is None:
            st.warning("Please upload a video first.")
            st.session_state.running = False
            st.stop()
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.close()
        cap = cv2.VideoCapture(tfile.name)

    if not cap.isOpened():
        st.error("Could not open the video source. Check your camera or file.")
        st.session_state.running = False
        st.stop()

    tracker.conf = conf
    tracker.reset()  # IDs malli 1 nundi start
    status_box.metric("Status", "Running")

    try:
        while cap.isOpened():
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                break  # video ayipoindi

            # CPU speed kosam frame size taggistunnam
            h, w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame, (640, int(h * 640 / w)))

            frame, count = tracker.process_frame(frame)

            fps = 1.0 / max(time.time() - t0, 1e-6)
            count_box.metric("Objects detected", count)
            fps_box.metric("FPS", f"{fps:.1f}")
            video_area.image(frame, channels="BGR", width="stretch")
    finally:
        cap.release()

    st.session_state.running = False
    status_box.metric("Status", "Stopped")
    st.info("Detection finished. Press Start to run again.")
else:
    video_area.info("Choose a source in the sidebar and press ▶ Start.")