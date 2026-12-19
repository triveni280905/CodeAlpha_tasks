# test_tracking.py
# Purpose: webcam tho detection + tracking test

import cv2
from tracking_engine import ObjectTracker

tracker = ObjectTracker(conf=0.4)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame, count = tracker.process_frame(frame)

    cv2.putText(frame, f"Objects: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imshow("Tracking Test (press q to quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()