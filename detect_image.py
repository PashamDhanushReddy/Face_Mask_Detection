"""
detect_image.py — Face Mask Detection on a Static / Uploaded Image
Usage: python detect_image.py --image path/to/image.jpg

Detects faces, classifies Mask / No Mask, draws bounding boxes with confidence,
and saves the annotated result as output_result.jpg.
"""

import argparse
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
MODEL_PATH = "face_mask_detector.h5"
DETECTOR_MODEL_PATH = "face_detector.tflite"
IMG_SIZE = 224
OUTPUT_PATH = "output_result.jpg"

# Colors (BGR format)
GREEN = (0, 200, 0)
RED   = (0, 0, 220)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# ─────────────────────────────────────────────
# Load model & cascades
# ─────────────────────────────────────────────
def load_resources():
    """Load the trained model and MediaPipe Tasks face detector."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"[ERROR] Model file '{MODEL_PATH}' not found.")
    if not os.path.exists(DETECTOR_MODEL_PATH):
        raise FileNotFoundError(f"[ERROR] Detector model '{DETECTOR_MODEL_PATH}' not found.")
        
    print("[INFO] Loading face mask detection model...")
    model = load_model(MODEL_PATH)

    print("[INFO] Initializing MediaPipe Tasks Face Detector...")
    base_options = python.BaseOptions(model_asset_path=DETECTOR_MODEL_PATH)
    options = vision.FaceDetectorOptions(base_options=base_options)
    detector = vision.FaceDetector.create_from_options(options)

    return model, detector


def predict_mask(face_img, model):
    """
    Preprocess a face ROI and predict mask probability.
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
        return "Mask", mask_prob, GREEN
    else:
        return "No Mask", no_mask_prob, RED


def draw_annotation(image, x, y, w, h, label, confidence, color):
    """Draw bounding box and label on the image."""
    # Bounding box
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

    # Label background
    label_text = f"{label}: {confidence * 100:.1f}%"
    (text_w, text_h), baseline = cv2.getTextSize(
        label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
    )
    cv2.rectangle(
        image,
        (x, y - text_h - baseline - 8),
        (x + text_w + 4, y),
        color, -1
    )
    cv2.putText(
        image, label_text,
        (x + 2, y - baseline - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2
    )


def detect_masks_in_image(image_path, model, detector):
    """Run face detection and mask classification on the image."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"[ERROR] Could not read image: '{image_path}'")

    h, w = image.shape[:2]
    original = image.copy()
    
    # MediaPipe Tasks RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    
    detection_result = detector.detect(mp_image)

    if not detection_result.detections:
        print("[WARNING] No faces detected.")
        cv2.putText(image, "No faces detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    else:
        print(f"[INFO] Detected {len(detection_result.detections)} face(s).")
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            dx, dy = bbox.origin_x, bbox.origin_y
            dw, dh = bbox.width, bbox.height
            
            dx, dy = max(0, dx), max(0, dy)
            dw, dh = min(dw, w - dx), min(dh, h - dy)

            face_roi = original[dy:dy+dh, dx:dx+dw]
            if face_roi.size == 0: continue
            
            label, confidence, color = predict_mask(face_roi, model)
            draw_annotation(image, dx, dy, dw, dh, label, confidence, color)

    # Add title banner
    banner_h = 40
    banner = np.zeros((banner_h, image.shape[1], 3), dtype=np.uint8)
    banner[:] = (30, 30, 30)
    cv2.putText(
        banner, "Face Mask Detection System (AI Enhanced)",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 240, 0), 2
    )
    result = np.vstack([banner, image])

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Face Mask Detection on a Static Image"
    )
    parser.add_argument(
        "--image", required=True,
        help="Path to the input image file (jpg, png, etc.)"
    )
    args = parser.parse_args()

    # Load model and cascade
    model, face_cascade = load_resources()

    # Run detection
    result = detect_masks_in_image(args.image, model, face_cascade)

    # Save output
    cv2.imwrite(OUTPUT_PATH, result)
    print(f"\n[INFO] Result saved to: {OUTPUT_PATH}")

    # Display result
    print("[INFO] Press any key in the image window to close.")
    cv2.imshow("Face Mask Detection — Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
