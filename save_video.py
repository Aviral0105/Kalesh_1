import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf
import time
import os
import torch

# ==========================================
# ⚙️ 1. CONFIGURATION
# ==========================================
VIDEO_PATH = 'test_videos/test_video_8.mp4' 
MODEL_PATH = 'models/fusion_model_final.keras'

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Colors for visualization (BGR)
COLORS = {
    'Angry': (0, 0, 255),    'Disgust': (0, 100, 0),
    'Fear': (128, 0, 128),   'Happy': (0, 255, 0),
    'Neutral': (200, 200, 200), 'Sad': (255, 0, 0),
    'Surprise': (0, 255, 255)
}

# Output settings
OUTPUT_DIR = 'output_videos'
SAVE_VIDEO = True # Set to False to skip saving

# ==========================================
# 2. LOAD MODEL & TOOLS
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
# 3. PROCESSING FUNCTION (3-Stream Feature Extractor)
# ==========================================
def extract_features(frame, box):
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    
    # Padding for Context (Body)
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
        face_input = np.expand_dims(np.expand_dims(face_resized, axis=-1), axis=0)
    except: return None 

    # --- STREAM 2: CONTEXT ---
    try:
        context_resized = cv2.resize(body_crop, (224, 224)) / 255.0
        context_input = np.expand_dims(context_resized, axis=0) 
    except: return None

    # --- STREAM 3: POSE (Simplified - no MediaPipe) ---
    pose_vec = np.zeros(12, dtype=np.float32)
    pose_input = np.expand_dims(pose_vec, axis=0)

    return {'face_input': face_input.astype(np.float32), 
            'context_input': context_input.astype(np.float32), 
            'pose_input': pose_input.astype(np.float32)}

# ==========================================
# 4. MAIN VIDEO LOOP WITH SAVE OPTION
# ==========================================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ Error: Could not open video at {VIDEO_PATH}. Check file path.")
    exit()

# Get video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"📹 Video Properties: {width}x{height} @ {fps} FPS")

# Setup video writer if saving is enabled
video_writer = None
output_path = None

if SAVE_VIDEO:
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_filename = f"emotion_detection_{timestamp}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not video_writer.isOpened():
        print(f"⚠️ Warning: Could not create video writer. Video won't be saved.")
        video_writer = None
    else:
        print(f"💾 Video will be saved to: {output_path}")

print("🟢 Processing started... Press 'q' to quit.")

frame_count = 0
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret: break

    frame_count += 1
    
    if frame_count % 30 == 0:
        print(f"   Progress: {frame_count}/{total_frames} frames processed")

    # Run YOLO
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
                
                # Boost Happy (1.8) and Sad (1.7), Suppress Disgust (0.1) and Neutral (0.8)
                bias_correction_vector = np.array([1.1, 0.1, 1.1, 1.8, 0.8, 1.7, 1.5], dtype=np.float32) 
                weighted_preds = preds * bias_correction_vector
                
                idx = np.argmax(weighted_preds) # Find new winner
                
                label = EMOTIONS[idx]
                conf = preds[idx] 
                
                # Draw Visualization
                x1, y1, x2, y2 = map(int, box)
                color = COLORS.get(label, (255, 255, 255))
                
                # Draw Box and Label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text_label = f"{label} {conf:.0%}"
                cv2.putText(frame, text_label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Write frame to output video
    if video_writer is not None:
        video_writer.write(frame)

    # Display (Optional)
    cv2.imshow('Crowd Emotion System (Offline)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

# 5. RELEASE RESOURCES
cap.release()
if video_writer is not None:
    video_writer.release()
cv2.destroyAllWindows()

elapsed = time.time() - start_time

# Print summary
print("\n" + "="*60)
print("✅ PROCESSING COMPLETE")
print("="*60)
print(f"📊 Total Frames Processed: {frame_count}")
print(f"⏱️ Total Processing Time: {elapsed:.2f} seconds")
print(f"⚡ Average FPS: {frame_count/elapsed:.2f}")

if video_writer is not None:
    print(f"💾 Output Video Saved: {output_path}")

print("="*60 + "\n")