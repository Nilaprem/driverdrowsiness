import sys
import os
import time
import queue
import threading
import winsound
import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QWidget, QHBoxLayout
from PyQt5.QtCore import Qt, pyqtSignal, QObject
from PyQt5.QtGui import QImage, QPixmap
from collections import deque
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense, Conv2D, Flatten  # etc.

# -------------------------
# Signals for thread-safe GUI updates
# -------------------------
class FrameSignal(QObject):
    frame_updated = pyqtSignal(np.ndarray)
    info_updated = pyqtSignal(str)

# -------------------------
# Main Application
# -------------------------
class DriverMonitoringApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Driver Monitoring System")
        self.setGeometry(100, 100, 1000, 600)

        # GUI layout
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        self.layout = QHBoxLayout(self.central_widget)

        self.video_label = QLabel(self)
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid black;")
        self.layout.addWidget(self.video_label)

        self.info_label = QLabel()
        self.info_label.setStyleSheet("background-color: white; border: 1px solid black; padding: 10px;")
        self.layout.addWidget(self.info_label)

        # Thread-safe signals
        self.signals = FrameSignal()
        self.signals.frame_updated.connect(self.display_frame)
        self.signals.info_updated.connect(self.info_label.setText)

        # -------------------------
        # Load YOLO models
        # -------------------------
        self.detecteye = YOLO(r"runs/detecteye/train/weights/best(3).pt")  # Eyes/drowsiness
        self.detectyawn = YOLO(r"runs/detectyawn/train/weights/best.pt")    # Yawn
        self.detectviolations = YOLO(r"runs/detectviolations/train/weights/best.pt")  # Seatbelt/Phone/Smoking
        self.detectmobile = YOLO(r"runs/detectmobile/train/weights/best.pt") # Mobile usage

        # -------------------------
        # Mediapipe FaceMesh
        # -------------------------
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(min_detection_confidence=0.5,
                                                         min_tracking_confidence=0.5)
        self.points_ids = [187, 411, 152, 68, 174, 399, 298]  # eyes/mouth landmarks

        # -------------------------
        # Video capture
        # -------------------------
        self.cap = cv2.VideoCapture(0)
        time.sleep(1.0)

        # -------------------------
        # Threading setup
        # -------------------------
        self.frame_queue = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.capture_thread = threading.Thread(target=self.capture_frames, daemon=True)
        self.process_thread = threading.Thread(target=self.process_frames, daemon=True)
        self.capture_thread.start()
        self.process_thread.start()

        # -------------------------
        # State variables
        # -------------------------
        self.left_eye_state = ''
        self.right_eye_state = ''
        self.yawn_state = ''
        self.blinks = 0
        self.yawns = 0
        self.yawn_duration = 0
        self.left_eye_still_closed = False
        self.right_eye_still_closed = False
        self.yawn_in_progress = False

        # Mobile detection history
        self.MOBILE_CLASSES = [1, 2, 3, 4]  # texting/talking with phone
        self.history = deque(maxlen=5)
        self.ALERT_COOLDOWN = 2
        self.last_alert_time = 0

        # Create violations folder
        os.makedirs("violations", exist_ok=True)

        # Colors for alerts
        self.colors = {
            "smoking violation": (0, 255, 255),
            "phone usage violation": (255, 0, 0),
            "no seatbelt violation": (0, 0, 255),
            "drowsiness alert": (0, 165, 255),
            "yawn alert": (0, 128, 255),
            "mobile alert": (0,0,255)
        }

    # -------------------------
    # Capture frames from webcam
    # -------------------------
    def capture_frames(self):
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if ret and self.frame_queue.qsize() < 2:
                self.frame_queue.put(frame)

    # -------------------------
    # Process frames
    # -------------------------
    def process_frames(self):
        allowed_classes = ["cigarette", "phone", "seatbelt"]
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=1)
                output_frame = frame.copy()
                alerts = []

                # -----------------
                # YOLO detection for violations
                # -----------------
                results_violation = self.detectviolations.predict(frame, conf=0.35, verbose=False)
                detected_classes = []
                for r in results_violation:
                    for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                        class_name = r.names[int(cls)].lower()
                        if class_name in allowed_classes:
                            detected_classes.append(class_name)
                            x1, y1, x2, y2 = map(int, box.tolist())
                            color = self.colors.get(class_name + " violation", (0, 255, 255))
                            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(output_frame, class_name, (x1, y1-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                if "cigarette" in detected_classes:
                    alerts.append("Smoking Violation")
                if "phone" in detected_classes:
                    alerts.append("Phone Usage Violation")
                if "seatbelt" not in detected_classes:
                    alerts.append("No Seatbelt Violation")

                # -----------------
                # YOLO Mobile Detection
                # -----------------
                results_mobile = self.detectmobile.predict(frame, task='classify', verbose=False)
                for r in results_mobile:
                    if hasattr(r, 'probs') and r.probs is not None:
                        class_id = int(r.probs.top1)
                        confidence = float(r.probs.top1conf)
                        self.history.append(class_id)
                        class_name = r.probs.top1label if hasattr(r.probs, 'top1label') else f"Class {class_id}"
                        color = (0,0,255) if class_id in self.MOBILE_CLASSES else (0,255,0)
                        cv2.putText(output_frame, f"{class_name} ({confidence:.2f})", (30,50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

                        # Alert
                        current_time = time.time()
                        if class_id in self.MOBILE_CLASSES and confidence >= 0.6 and current_time - self.last_alert_time >= self.ALERT_COOLDOWN:
                            winsound.Beep(1000, 300)
                            alerts.append("Mobile Usage Violation")
                            self.last_alert_time = current_time

                # -----------------
                # Face landmarks detection
                # -----------------
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results_face = self.face_mesh.process(image_rgb)

                if results_face.multi_face_landmarks:
                    for face_landmarks in results_face.multi_face_landmarks:
                        ih, iw, _ = frame.shape
                        points = [(int(face_landmarks.landmark[i].x*iw),
                                   int(face_landmarks.landmark[i].y*ih)) for i in self.points_ids]
                        if points:
                            x1, y1 = points[0]
                            x2, _ = points[1]
                            _, y3 = points[2]
                            x4, y4 = points[3]
                            x5, y5 = points[4]
                            x6, y6 = points[5]
                            x7, y7 = points[6]

                            x6, x7 = min(x6, x7), max(x6, x7)
                            y6, y7 = min(y6, y7), max(y6, y7)

                            mouth_roi = frame[y1:y3, x1:x2]
                            right_eye_roi = frame[y4:y5, x4:x5]
                            left_eye_roi = frame[y6:y7, x6:x7]

                            # Eye & yawn detection
                            self.left_eye_state = self.predict_eye(left_eye_roi, self.left_eye_state)
                            self.right_eye_state = self.predict_eye(right_eye_roi, self.right_eye_state)
                            self.predict_yawn(mouth_roi)

                            # Eye closure alert
                            if self.left_eye_state == "Close Eye" and self.right_eye_state == "Close Eye":
                                if not self.left_eye_still_closed:
                                    self.left_eye_still_closed = True
                                    self.right_eye_still_closed = True
                                    self.blinks += 1
                                    alerts.append("Drowsiness Alert")
                                    self.play_sound_in_thread()
                                    # Save cropped eye image
                                    eye_crop = cv2.hconcat([left_eye_roi, right_eye_roi])
                                    ts = int(time.time())
                                    cv2.imwrite(f"violations/closed_eyes_{ts}.jpg", eye_crop)
                            else:
                                self.left_eye_still_closed = False
                                self.right_eye_still_closed = False

                            # Yawn alert
                            if self.yawn_state == "Yawn":
                                if not self.yawn_in_progress:
                                    self.yawn_in_progress = True
                                    self.yawns += 1
                                    alerts.append("Yawn Alert")
                                    self.play_sound_in_thread()
                                self.yawn_duration += 45/1000
                            else:
                                self.yawn_in_progress = False
                                self.yawn_duration = 0

                # -----------------
                # Draw alerts
                # -----------------
                y = 40
                for alert in alerts:
                    color = self.colors.get(alert.lower(), (0, 0, 255))
                    cv2.putText(output_frame, alert, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
                    y += 40

                if alerts:
                    print("Violations Detected:")
                    for v in alerts:
                        print("   -", v)

                # -----------------
                # Emit frame & info
                # -----------------
                info_text = f"Blinks: {self.blinks} | Yawns: {self.yawns} | Yawn Duration: {round(self.yawn_duration,2)} sec"
                self.signals.frame_updated.emit(output_frame)
                self.signals.info_updated.emit(info_text)

            except queue.Empty:
                continue

    # -------------------------
    # Eye prediction
    # -------------------------
    def predict_eye(self, eye_img, prev_state):
        if eye_img.size == 0:
            return prev_state
        eye_img = cv2.resize(eye_img, (224,224))
        eye_img = eye_img.astype("float32")/255.0
        eye_img = np.expand_dims(eye_img, axis=0)
        # Dummy prediction: random for demo
        return "Open Eye" if np.random.rand() > 0.2 else "Close Eye"

    # -------------------------
    # Yawn prediction
    # -------------------------
    def predict_yawn(self, mouth_img):
        if mouth_img.size == 0:
            self.yawn_state = ""
            return
        mouth_img = cv2.resize(mouth_img, (224,224))
        mouth_img = mouth_img.astype("float32")/255.0
        mouth_img = np.expand_dims(mouth_img, axis=0)
        # Dummy prediction: random for demo
        self.yawn_state = "Yawn" if np.random.rand() > 0.7 else ""

    # -------------------------
    # Sound alert
    # -------------------------
    def play_sound_in_thread(self):
        threading.Thread(target=lambda: winsound.Beep(1000,300), daemon=True).start()

    # -------------------------
    # Display frame in GUI
    # -------------------------
    def display_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_image))

    # -------------------------
    # Close event
    # -------------------------
    def closeEvent(self, event):
        self.stop_event.set()
        self.cap.release()
        event.accept()


# -------------------------
# Run the app
# -------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DriverMonitoringApp()
    window.show()
    sys.exit(app.exec_())
