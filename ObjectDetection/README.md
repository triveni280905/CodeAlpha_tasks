# 🎯 Real-Time Everyday Object Detection and Tracking

A simple AI application that detects and tracks everyday objects in real time using a webcam or an uploaded video. Built with **YOLO**, **Deep SORT**, **OpenCV** and **Streamlit**.

> Developed as **Task 4** of the **CodeAlpha AI Internship**.

![Demo](screenshots/demo.png)

## ✨ Features

- Real-time object detection using a laptop webcam
- Upload a video file for detection and tracking
- Bounding boxes with object names and confidence scores
- Unique tracking ID for every object (IDs stay consistent while objects move)
- Live count of currently detected objects and FPS display
- Start / Stop controls and an adjustable confidence threshold
- Clean, modern Streamlit interface
- Runs on a normal laptop CPU, no GPU needed

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Object Detection | Ultralytics YOLO11 (nano, pre-trained on COCO) |
| Object Tracking | Deep SORT (`deep-sort-realtime`) |
| Video Processing | OpenCV |
| User Interface | Streamlit |

## 🧠 How It Works

```
Webcam / Video  →  OpenCV reads frames  →  YOLO detects objects
      →  Deep SORT assigns unique IDs  →  Boxes + labels drawn  →  Streamlit display
```

1. **OpenCV** reads frames from the webcam or video file.
2. **YOLO** detects objects in each frame (class, box, confidence).
3. **Deep SORT** matches detections across frames and gives each object a unique ID.
4. The annotated frame, object count and FPS are shown live in the Streamlit app.

## 📁 Project Structure

```
CodeAlpha_ObjectDetection/
├── app.py                # Streamlit user interface
├── tracking_engine.py    # YOLO + Deep SORT logic
├── test_yolo.py          # Detection-only test script
├── test_tracking.py      # Detection + tracking test script
├── requirements.txt      # Python dependencies
├── screenshots/          # Demo screenshots
└── README.md
```

## 🚀 Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/triveni280905/CodeAlpha_ObjectDetection.git
cd CodeAlpha_ObjectDetection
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

The app opens at `http://localhost:8501`. The YOLO model (`yolo11n.pt`) downloads automatically on the first run.

## 🎮 How to Use

1. Choose **Webcam** or **Upload Video** in the sidebar.
2. Adjust the **confidence threshold** if needed.
3. Click **▶ Start** to begin detection and tracking.
4. Click **⏹ Stop** to end.

## 📌 Detectable Objects

The pre-trained model recognizes the 80 COCO classes, including: `person`, `bottle`, `cup`, `cell phone`, `laptop`, `book`, `chair`, `keyboard`, `mouse`, `backpack`, `clock`, `scissors` and more.

## ⚠️ Limitations

- Only the 80 COCO classes are supported. Objects such as pens or spectacles are not detected by this pre-trained model.
- Performance depends on the CPU; the nano model is used for speed.
- IDs may change if an object is hidden for a long time or leaves the frame.

## 🔮 Future Improvements

- Fine-tune the model on a custom dataset for more object types
- Save the processed output video
- Object-wise count statistics and charts

## 👩‍💻 Author

TRIVENI PASUPULETI
AIML Student | CodeAlpha AI Intern
GitHub: [triveni280905](https://github.com/YOUR_GITHUB_USERNAME)

## 🙏 Acknowledgements

- [CodeAlpha](https://www.codealpha.tech) for the internship opportunity
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime)
- [Streamlit](https://streamlit.io) and [OpenCV](https://opencv.org)