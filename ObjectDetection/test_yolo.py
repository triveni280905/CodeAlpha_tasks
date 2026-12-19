# test_yolo.py
# Purpose: Check chestundi YOLO + webcam correct ga work avtunnayo leda

import cv2
from ultralytics import YOLO

# 1. Pre-trained YOLO nano model load (first time auto-download avthundi)
model = YOLO("yolo11s.pt")

# 2. Webcam open (0 = laptop's default camera)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ok, frame = cap.read()          # oka frame chadavadam
    if not ok:
        print("Camera frame raale. Camera check cheyyandi.")
        break

    results = model(frame, verbose=False)[0]   # frame lo objects detect
    annotated = results.plot()                 # boxes + labels + confidence draw

    cv2.imshow("YOLO Test (press q to quit)", annotated)

    # 'q' press chesthe stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()