"""
detect_live_video.py — Real-Time Face Mask Detection via Webcam
Usage: python detect_live_video.py

Opens the default webcam, detects faces in each frame, and classifies
each face as Mask or No Mask with confidence %. Press Q to quit.
"""

import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
MODEL_PATH    = "face_mask_detector.h5"
CASCADE_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE      = 224
WEBCAM_INDEX  = 0      # Change to 1 if default camera doesn't work

# Colors (BGR)
GREEN        = (0, 200, 0)
RED          = (0, 0, 220)
YELLOW       = (0, 200, 255)
WHITE        = (255, 255, 255)
DARK_BG      = (20, 20, 20)
HIGHLIGHT    = (0, 215, 255)


def load_resources():
    """Load the trained model and Haar Cascade face detector."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"[ERROR] Model file '{MODEL_PATH}' not found.\n"
            "Please run the Jupyter Notebook to train and save the model first."
        )
    print("[INFO] Loading face mask detection model...")
    model = load_model(MODEL_PATH)

    print("[INFO] Loading Haar Cascade face detector...")
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError("[ERROR] Failed to load Haar Cascade classifier.")

    return model, face_cascade


def predict_mask(face_img, model):
    """
    Preprocess face ROI and return prediction.
    Returns: label (str), confidence (float), color (tuple)
    """
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
    face_array = img_to_array(face_resized)
    face_array = preprocess_input(face_array)
    face_array = np.expand_dims(face_array, axis=0)

    preds = model.predict(face_array, verbose=0)[0]
    mask_prob, no_mask_prob = preds[0], preds[1]

    if mask_prob > no_mask_prob:
        return "Mask Detected", mask_prob, GREEN
    else:
        return "No Mask!", no_mask_prob, RED


def draw_face_box(frame, x, y, w, h, label, confidence, color):
    """Draw a bounding box and label on the frame."""
    # Draw box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Corner accents for premium look
    corner_len = 15
    thickness = 3
    for (cx, cy, dx, dy) in [
        (x, y, 1, 1), (x+w, y, -1, 1),
        (x, y+h, 1, -1), (x+w, y+h, -1, -1)
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), HIGHLIGHT, thickness)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), HIGHLIGHT, thickness)

    # Label background
    label_text = f"{label}  {confidence * 100:.1f}%"
    (tw, th), baseline = cv2.getTextSize(
        label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    label_y = max(y - 10, th + 10)
    cv2.rectangle(
        frame,
        (x, label_y - th - baseline - 6),
        (x + tw + 8, label_y + 2),
        color, -1
    )
    cv2.putText(
        frame, label_text,
        (x + 4, label_y - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2
    )


def draw_hud(frame, fps, face_count, frame_w):
    """Draw the HUD overlay (title bar + FPS + face count)."""
    # Top bar
    cv2.rectangle(frame, (0, 0), (frame_w, 45), DARK_BG, -1)
    cv2.putText(
        frame, "Real-Time Face Mask Detection System",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, HIGHLIGHT, 2
    )

    # FPS (bottom-left)
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, fps_text,
        (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2
    )

    # Face count (bottom-right)
    face_text = f"Faces: {face_count}"
    (fw, _), _ = cv2.getTextSize(face_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(
        frame, face_text,
        (frame_w - fw - 10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2
    )

    # Quit hint
    cv2.putText(
        frame, "Press Q to Quit",
        (frame_w // 2 - 65, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1
    )


def main():
    model, face_cascade = load_resources()

    print(f"[INFO] Starting webcam (index={WEBCAM_INDEX})...")
    cap = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        raise RuntimeError(
            "[ERROR] Cannot open webcam. "
            "Make sure your webcam is connected, or change WEBCAM_INDEX."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("[INFO] Webcam started. Press Q to quit.\n")

    # FPS tracking
    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame. Exiting...")
            break

        frame_w = frame.shape[1]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        original = frame.copy()

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
        )

        face_count = len(faces)

        for (x, y, w, h) in faces:
            face_roi = original[y:y+h, x:x+w]
            if face_roi.size == 0:
                continue
            label, confidence, color = predict_mask(face_roi, model)
            draw_face_box(frame, x, y, w, h, label, confidence, color)

        # FPS calculation
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        # Draw HUD
        draw_hud(frame, fps, face_count, frame_w)

        cv2.imshow("Face Mask Detection — Live Video", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Quit signal received. Stopping...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Detection stopped.")


if __name__ == "__main__":
    main()
