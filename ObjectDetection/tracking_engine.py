# tracking_engine.py
# Purpose: YOLO (detection) + Deep SORT (tracking) ni okate class lo combine chestundi

import cv2
import torch
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


class ObjectTracker:
    def __init__(self, conf=0.4, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)        # pre-trained YOLO
        self.names = self.model.names        # class names (bottle, cup, ...)
        self.conf = conf                     # minimum confidence
        self.tracker = self._new_tracker()

    def _new_tracker(self):
        # Deep SORT ki bundled MobileNet weights pata format lo unnayi.
        # Ee load kosam matrame weights_only=False allow chesi, tarvata normal ki techestam.
        original_load = torch.load
        torch.load = lambda *args, **kwargs: original_load(
            *args, **{**kwargs, "weights_only": False}
        )
        try:
            return DeepSort(max_age=30, n_init=3)
        finally:
            torch.load = original_load

    def reset(self):
        # Kotta video/session start chesinappudu IDs 1 nundi start avvadaniki
        self.tracker = self._new_tracker()

    def process_frame(self, frame):
        # 1. YOLO tho objects detect
        result = self.model(frame, conf=self.conf, verbose=False)[0]

        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            score = float(box.conf[0])
            cls_id = int(box.cls[0])
            # Deep SORT format: ([left, top, width, height], confidence, class)
            detections.append(([x1, y1, x2 - x1, y2 - y1], score, cls_id))

        # 2. Deep SORT tho tracking (unique IDs)
        tracks = self.tracker.update_tracks(detections, frame=frame)

        # 3. Boxes + labels + IDs draw
        count = 0
        for t in tracks:
            # confirm kani lekapothe, ee frame lo kanipinchani objects skip
            if not t.is_confirmed() or t.time_since_update > 0:
                continue

            left, top, right, bottom = map(int, t.to_ltrb())
            cls_id = t.get_det_class()
            score = t.get_det_conf()
            name = self.names[cls_id] if cls_id is not None else "object"
            label = f"ID {t.track_id} | {name}"
            if score is not None:
                label += f" {score:.2f}"

            # Box
            cv2.rectangle(frame, (left, top), (right, bottom), (80, 200, 120), 2)
            # Label background + text
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (left, top - h - 10), (left + w + 8, top), (80, 200, 120), -1)
            cv2.putText(frame, label, (left + 4, top - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
            count += 1

        return frame, count