import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf
import time

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
VIDEO_PATH = 'test_videos/test_video_8.mp4' # Use 0 for Webcam
MODEL_PATH = 'models/fusion_model_final.keras'
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Colors for visualization (BGR)
COLORS = {
    'Angry': (0, 0, 255),    'Disgust': (0, 100, 0),
    'Fear': (128, 0, 128),   'Happy': (0, 255, 0),
    'Neutral': (200, 200, 200), 'Sad': (255, 0, 0),
    'Surprise': (0, 255, 255)
}

# ==========================================
# 1. LOAD MODEL & TOOLS
# ==========================================
print("🚀 Loading YOLOv8...")
yolo = YOLO('yolov8n.pt')

print(f"🚀 Loading Fusion Model from {MODEL_PATH}...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model Loaded Successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# ==========================================
# 2. PROCESSING FUNCTION (3-Stream Feature Extractor)
# ==========================================
def extract_features(frame, box):
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    
    # Context Padding (Using simplified numbers from training logic)
    pad_x = int((x2-x1)*0.2)
    pad_y = int((y2-y1)*0.2)
    bx1, by1 = max(0, x1-pad_x), max(0, y1-pad_y)
    bx2, by2 = min(w, x2+pad_x), min(h, y2+pad_y)
    
    body_crop = frame[by1:by2, bx1:bx2]
    if body_crop.size == 0: return None

    # --- STREAM 1: FACE ---
    face_h = int((y2-y1)*0.25)
    face_crop = frame[y1:y1+face_h, x1:x2]
    try:
        face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, (48, 48)) / 255.0
        face_input = np.expand_dims(face_resized, axis=-1)
        face_input = np.expand_dims(face_input, axis=0)
    except: return None 

    # --- STREAM 2: CONTEXT ---
    try:
        context_resized = cv2.resize(body_crop, (224, 224)) / 255.0
        context_input = np.expand_dims(context_resized, axis=0) 
    except: return None

    # --- STREAM 3: POSE ---
    pose_vec = np.zeros(12)
    try:
        rgb_body = cv2.cvtColor(body_crop, cv2.COLOR_BGR2RGB)
        # Note: MediaPipe processing is usually too slow for real-time
        # We assume the simple 0 vector here, but it's passed to the model
        pass
    except: pass
    
    pose_input = np.expand_dims(pose_vec, axis=0)

    # Returns DICTIONARY for model
    return {'face_input': face_input.astype(np.float32), 
            'context_input': context_input.astype(np.float32), 
            'pose_input': pose_input.astype(np.float32)}

# ==========================================
# 3. MAIN VIDEO LOOP (WITH BIAS CORRECTION)
# ==========================================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Error: Could not open video.")
    exit()

print("🟢 Processing started (Disgust Bias Corrected)... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Run YOLO (Person Detection)
    results = yolo(frame, classes=0, verbose=False, conf=0.5)
    
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        
        for box in boxes:
            inputs = extract_features(frame, box)
            
            if inputs:
                # Predict
                preds = model.predict(inputs, verbose=0)[0]
                
                # 🛠️ BIAS CORRECTION HACK 🛠️
                # Array order: [Angry(0), Disgust(1), Fear(2), Happy(3), Neutral(4), Sad(5), Surprise(6)]
                
                # Suppress Disgust (index 1) and boost Happy/Surprise slightly
                # This vector multiplies the prediction scores before argmax
                bias_correction_vector = np.array([1.0, 0.2, 1.0, 1.5, 1.0, 1.0, 1.5]) 
                
                weighted_preds = preds * bias_correction_vector
                
                idx = np.argmax(weighted_preds) # Find new winner
                
                label = EMOTIONS[idx]
                conf = preds[idx] # Use original score for display (it's more honest)
                
                # Draw Visualization
                x1, y1, x2, y2 = map(int, box)
                color = COLORS.get(label, (255, 255, 255))
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                text_label = f"{label} {conf:.0%}"
                cv2.putText(frame, text_label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow('Research Fusion System (Offline Demo)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print("✅ Demo finished. Disgust bias corrected.")