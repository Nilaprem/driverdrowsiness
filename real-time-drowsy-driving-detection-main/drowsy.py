# import cv2
# import numpy as np
# from ultralytics import YOLO
# from tensorflow.keras.models import load_model
# import mediapipe as mp
# import winsound

# # -------------------------------
# # Load models
# # -------------------------------
# yolo_eye = YOLO(r"D:\drivermonitoringproject2\real-time-drowsy-driving-detection-main\runs\detecteye\train\weights\best (3).pt")
# drowsy_model = load_model(r"D:\drivermonitoringproject2\real-time-drowsy-driving-detection-main\runs\detecteye\train\weights\cnn_lstm_model.h5")

# # -------------------------------
# # Mediapipe FaceMesh
# # -------------------------------
# mp_face_mesh = mp.solutions.face_mesh
# face_mesh = mp_face_mesh.FaceMesh(
#     max_num_faces=1,
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5
# )

# # Eye landmark indices
# LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
# RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# # -------------------------------
# # Drowsiness parameters
# # -------------------------------
# CONSEC_FRAMES = 10
# frame_counter = 0
# drowsy_alert = False

# # -------------------------------
# # Helper functions
# # -------------------------------
# def crop_eye(frame, landmarks, indices):
#     h, w, _ = frame.shape
#     pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
#     x1 = max(min(pt[0] for pt in pts) - 5, 0)
#     y1 = max(min(pt[1] for pt in pts) - 5, 0)
#     x2 = min(max(pt[0] for pt in pts) + 5, w)
#     y2 = min(max(pt[1] for pt in pts) + 5, h)
#     return frame[y1:y2, x1:x2]

# def predict_eye_state(crop):
#     results = yolo_eye.predict(crop, verbose=False)
#     boxes = results[0].boxes
#     if boxes is None or len(boxes) == 0:
#         return "Open Eye"
#     confs = boxes.conf.cpu().numpy()
#     cls_ids = boxes.cls.cpu().numpy()
#     max_idx = np.argmax(confs)
#     return "Close Eye" if int(cls_ids[max_idx]) == 1 else "Open Eye"

# def predict_drowsy(left_crop, right_crop):
#     left = cv2.resize(left_crop, (227, 227)) / 255.0
#     right = cv2.resize(right_crop, (227, 227)) / 255.0
#     X = np.stack([left, right], axis=0)
#     X = np.expand_dims(X, axis=0)  # Shape: (1,2,227,227,3)
#     pred = drowsy_model.predict(X, verbose=0)[0][0]
#     return "DROWSY" if pred > 0.5 else "NON-DROWSY"

# def play_alert():
#     winsound.Beep(1000, 500)

# # -------------------------------
# # Webcam loop
# # -------------------------------
# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     results = face_mesh.process(rgb_frame)

#     if results.multi_face_landmarks:
#         landmarks = results.multi_face_landmarks[0].landmark

#         left_eye_crop = crop_eye(frame, landmarks, LEFT_EYE_IDX)
#         right_eye_crop = crop_eye(frame, landmarks, RIGHT_EYE_IDX)

#         # YOLO eye detection
#         left_state = predict_eye_state(left_eye_crop)
#         right_state = predict_eye_state(right_eye_crop)

#         # CNN-LSTM drowsiness prediction
#         status = predict_drowsy(left_eye_crop, right_eye_crop)

#         # Alert if drowsy
#         if status == "DROWSY":
#             frame_counter += 1
#             if frame_counter >= CONSEC_FRAMES and not drowsy_alert:
#                 drowsy_alert = True
#                 play_alert()
#         else:
#             frame_counter = 0
#             drowsy_alert = False

#         color = (0, 0, 255) if drowsy_alert else (0, 255, 0)
#         cv2.putText(frame, f"Left Eye: {left_state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
#         cv2.putText(frame, f"Right Eye: {right_state}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
#         cv2.putText(frame, f"STATUS: {status}", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

#     cv2.imshow("Driver Drowsiness Detection", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()


import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import mediapipe as mp
import winsound
import os
from datetime import datetime

# -------------------------------
# Paths
# -------------------------------
YOLO_EYE_PATH = r"D:\drivermonitoringproject2\real-time-drowsy-driving-detection-main\runs\detecteye\train\weights\best (3).pt"
CNN_LSTM_PATH = r"D:\drivermonitoringproject2\real-time-drowsy-driving-detection-main\runs\detecteye\train\weights\cnn_lstm_model.h5"
VIOLATION_DIR = "violations"
os.makedirs(VIOLATION_DIR, exist_ok=True)

# -------------------------------
# Load models
# -------------------------------
yolo_eye = YOLO(YOLO_EYE_PATH)
drowsy_model = load_model(CNN_LSTM_PATH)

# -------------------------------
# Mediapipe FaceMesh
# -------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Eye landmark indices
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# -------------------------------
# Drowsiness parameters
# -------------------------------
CONSEC_FRAMES = 10
frame_counter = 0
drowsy_alert = False
image_saved = False

# -------------------------------
# Helper functions
# -------------------------------
def crop_eye(frame, landmarks, indices):
    h, w, _ = frame.shape
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
    x1 = max(min(pt[0] for pt in pts) - 5, 0)
    y1 = max(min(pt[1] for pt in pts) - 5, 0)
    x2 = min(max(pt[0] for pt in pts) + 5, w)
    y2 = min(max(pt[1] for pt in pts) + 5, h)
    return frame[y1:y2, x1:x2]

def predict_eye_state(crop):
    results = yolo_eye.predict(crop, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return "Open Eye"
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy()
    max_idx = np.argmax(confs)
    return "Close Eye" if int(cls_ids[max_idx]) == 1 else "Open Eye"

def predict_drowsy(left_crop, right_crop):
    left = cv2.resize(left_crop, (227, 227)) / 255.0
    right = cv2.resize(right_crop, (227, 227)) / 255.0
    X = np.stack([left, right], axis=0)
    X = np.expand_dims(X, axis=0)  # Shape: (1,2,227,227,3)
    pred = drowsy_model.predict(X, verbose=0)[0][0]
    return "DROWSY" if pred > 0.5 else "NON-DROWSY"

def play_alert():
    winsound.Beep(1000, 500)

# -------------------------------
# Webcam loop
# -------------------------------
cap = cv2.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left_eye_crop = crop_eye(frame, landmarks, LEFT_EYE_IDX)
            right_eye_crop = crop_eye(frame, landmarks, RIGHT_EYE_IDX)

            # YOLO eye detection
            left_state = predict_eye_state(left_eye_crop)
            right_state = predict_eye_state(right_eye_crop)

            # CNN-LSTM drowsiness prediction
            status = predict_drowsy(left_eye_crop, right_eye_crop)

            # Alert and save images if both eyes are closed
            global frame_counter, drowsy_alert, image_saved
            if left_state == "Close Eye" and right_state == "Close Eye":
                frame_counter += 1
                if frame_counter >= CONSEC_FRAMES and not drowsy_alert:
                    drowsy_alert = True
                    play_alert()

                    if not image_saved:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        left_path = os.path.join(VIOLATION_DIR, f"left_eye_{timestamp}.jpg")
                        right_path = os.path.join(VIOLATION_DIR, f"right_eye_{timestamp}.jpg")
                        cv2.imwrite(left_path, left_eye_crop)
                        cv2.imwrite(right_path, right_eye_crop)
                        print(f"[INFO] Saved violation images: {left_path}, {right_path}")
                        image_saved = True
            else:
                frame_counter = 0
                drowsy_alert = False
                image_saved = False

            # Draw info
            color = (0, 0, 255) if drowsy_alert else (0, 255, 0)
            cv2.putText(frame, f"Left Eye: {left_state}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"Right Eye: {right_state}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"STATUS: {status}", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        cv2.imshow("Driver Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting...")
            break

finally:
    cap.release()
    cv2.destroyAllWindows()


