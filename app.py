"""
app.py — Flask Web Backend for Face Mask Detection System
Run: python app.py
Then open: http://127.0.0.1:5000
"""

import os
import io
import base64
import json
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
MODEL_PATH   = "face_mask_detector.h5"
DETECTOR_MODEL_PATH = "face_detector.tflite"
IMG_SIZE     = 224
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# ─────────────────────────────────────────────
# Load model & MediaPipe Tasks at startup
# ─────────────────────────────────────────────
model = None
detector = None

def load_resources():
    global model, detector
    if not os.path.exists(MODEL_PATH):
        print(f"[WARNING] Model '{MODEL_PATH}' not found. Train first via the Jupyter Notebook.")
        return False
    
    if not os.path.exists(DETECTOR_MODEL_PATH):
        print(f"[WARNING] Face detector model '{DETECTOR_MODEL_PATH}' not found. Downloading...")
        # (This should have been handled by the task boundary, but adding check here)
        return False
        
    print("[INFO] Loading face mask model...")
    model = load_model(MODEL_PATH)
    
    print("[INFO] Initializing MediaPipe Tasks Face Detector...")
    base_options = python.BaseOptions(model_asset_path=DETECTOR_MODEL_PATH)
    options = vision.FaceDetectorOptions(base_options=base_options)
    detector = vision.FaceDetector.create_from_options(options)
    
    print("[INFO] Resources loaded ✅ (MediaPipe Tasks active)")
    return True

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def predict_face(face_img):
    """Predict mask/no-mask for a face BGR numpy array."""
    face_rgb     = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
    face_arr     = img_to_array(face_resized)
    face_arr     = preprocess_input(face_arr)
    face_arr     = np.expand_dims(face_arr, axis=0)
    preds        = model.predict(face_arr, verbose=0)[0]
    mask_prob, no_mask_prob = float(preds[0]), float(preds[1])
    label = "Mask" if mask_prob > no_mask_prob else "No Mask"
    confidence = max(mask_prob, no_mask_prob)
    return label, confidence, mask_prob, no_mask_prob


def draw_boxes(image, detections):
    """Draw bounding boxes and labels on the image."""
    GREEN = (0, 200, 0)
    RED   = (0, 0, 220)
    WHITE = (255, 255, 255)

    for det in detections:
        x, y, w, h = det['x'], det['y'], det['w'], det['h']
        label      = det['label']
        confidence = det['confidence']
        color      = GREEN if label == "Mask" else RED

        cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)

        text = f"{label}: {confidence*100:.1f}%"
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y = max(y - 10, th + 10)
        cv2.rectangle(image, (x, label_y - th - bl - 6), (x + tw + 8, label_y + 2), color, -1)
        cv2.putText(image, text, (x+4, label_y - bl - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    return image


def process_image_array(image_bgr):
    """Run detection on a BGR image array. Returns detections list + annotated image."""
    h, w = image_bgr.shape[:2]
    
    # MediaPipe Tasks expects mp.Image
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    
    # Detect faces
    detection_result = detector.detect(mp_image)

    detections = []
    if detection_result.detections:
        for detection in detection_result.detections:
            # 1. Get bounding box
            bbox = detection.bounding_box
            x, y = bbox.origin_x, bbox.origin_y
            dw, dh = bbox.width, bbox.height
            
            # Ensure coordinates are within image bounds
            x, y = max(0, x), max(0, y)
            dw, dh = min(dw, w - x), min(dh, h - y)

            # 2. Extract face ROI
            face_roi = image_bgr[y:y+dh, x:x+dw]
            if face_roi.size == 0:
                continue
                
            # 3. Predict Mask
            label, conf, mask_prob, no_mask_prob = predict_face(face_roi)
            
            detections.append({
                "x": int(x), "y": int(y), "w": int(dw), "h": int(dh),
                "label": label,
                "confidence": round(conf, 4),
                "mask_prob": round(mask_prob, 4),
                "no_mask_prob": round(no_mask_prob, 4)
            })

    annotated = draw_boxes(image_bgr.copy(), detections)
    return detections, annotated


def image_to_base64(image_bgr):
    """Convert BGR image to base64 JPEG string."""
    _, buffer = cv2.imencode('.jpg', image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode('utf-8')


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def status():
    return jsonify({
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "model_exists": os.path.exists(MODEL_PATH)
    })


@app.route('/api/predict_image', methods=['POST'])
def predict_image():
    """Endpoint: detect masks in an uploaded image file."""
    if model is None:
        return jsonify({"error": "Model not loaded. Please train via the Jupyter Notebook first."}), 503

    if 'image' not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "Empty filename."}), 400

    # Read image
    img_bytes = file.read()
    nparr     = np.frombuffer(img_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image_bgr is None:
        return jsonify({"error": "Could not decode image."}), 400

    detections, annotated = process_image_array(image_bgr)
    result_b64 = image_to_base64(annotated)

    return jsonify({
        "success": True,
        "face_count": len(detections),
        "detections": detections,
        "result_image": result_b64      # base64 JPEG
    })


@app.route('/api/predict_frame', methods=['POST'])
def predict_frame():
    """Endpoint: detect masks in a webcam frame (base64 encoded)."""
    if model is None:
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json()
    if not data or 'frame' not in data:
        return jsonify({"error": "No frame data."}), 400

    # Decode base64 frame
    frame_data = data['frame']
    if ',' in frame_data:
        frame_data = frame_data.split(',')[1]

    img_bytes = base64.b64decode(frame_data)
    nparr     = np.frombuffer(img_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image_bgr is None:
        return jsonify({"error": "Could not decode frame."}), 400

    detections, annotated = process_image_array(image_bgr)
    result_b64 = image_to_base64(annotated)

    return jsonify({
        "success": True,
        "face_count": len(detections),
        "detections": detections,
        "result_image": result_b64
    })


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == '__main__':
    load_resources()
    print("\n" + "="*50)
    print("  🎭 Face Mask Detection Web App")
    print("  URL: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
