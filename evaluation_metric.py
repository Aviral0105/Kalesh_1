import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf
import time

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
VIDEO_PATH = 'test_videos/test_video_6.mp4' # Use 0 for Webcam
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
# 2. PROCESSING FUNCTION (Without MediaPipe)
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
        face_input = np.expand_dims(face_resized, axis=-1)
        face_input = np.expand_dims(face_input, axis=0)
    except:
        return None 

    # --- STREAM 2: CONTEXT ---
    try:
        context_resized = cv2.resize(body_crop, (224, 224)) / 255.0
        context_input = np.expand_dims(context_resized, axis=0) 
    except:
        return None

    # --- STREAM 3: POSE (Simplified) ---
    pose_vec = np.zeros(12)
    try:
        body_width = x2 - x1
        body_height = y2 - y1
        center_x = (x1 + x2) / 2.0 / w
        center_y = (y1 + y2) / 2.0 / h
        aspect_ratio = body_width / body_height if body_height > 0 else 0
        
        pose_vec[0] = center_x
        pose_vec[1] = center_y
        pose_vec[2] = aspect_ratio
        pose_vec[3] = body_width / w
        pose_vec[4] = body_height / h
    except: 
        pass
    
    pose_input = np.expand_dims(pose_vec, axis=0)

    return {'face_input': face_input, 'context_input': context_input, 'pose_input': pose_input}

# ==========================================
# 3. METRICS TRACKING
# ==========================================
class MetricsTracker:
    def __init__(self):
        self.frame_times = []
        self.inference_times = []
        self.detected_emotions = []
        self.confidence_scores = []
        self.person_count = []
        
    def add_frame_time(self, elapsed):
        self.frame_times.append(elapsed)
    
    def add_inference_time(self, elapsed):
        self.inference_times.append(elapsed)
    
    def add_emotion(self, emotion, confidence):
        self.detected_emotions.append(emotion)
        self.confidence_scores.append(confidence)
    
    def add_person_count(self, count):
        self.person_count.append(count)
    
    def get_fps(self):
        if self.frame_times:
            avg_frame_time = np.mean(self.frame_times)
            return 1.0 / avg_frame_time if avg_frame_time > 0 else 0
        return 0
    
    def get_avg_inference_time(self):
        return np.mean(self.inference_times) if self.inference_times else 0
    
    def get_avg_confidence(self):
        return np.mean(self.confidence_scores) if self.confidence_scores else 0
    
    def get_emotion_distribution(self):
        from collections import Counter
        return dict(Counter(self.detected_emotions))
    
    def print_summary(self):
        print("\n" + "="*60)
        print("📊 PERFORMANCE METRICS SUMMARY")
        print("="*60)
        print(f"✅ Total Frames Processed: {len(self.frame_times)}")
        print(f"⏱️  Average Frame Time: {np.mean(self.frame_times)*1000:.2f} ms")
        print(f"🎬 Average FPS: {self.get_fps():.2f}")
        print(f"🧠 Average Inference Time: {self.get_avg_inference_time()*1000:.2f} ms")
        print(f"📈 Average Confidence Score: {self.get_avg_confidence():.2%}")
        print(f"👥 Avg People per Frame: {np.mean(self.person_count):.2f}")
        
        emotion_dist = self.get_emotion_distribution()
        print("\n😊 Emotion Distribution:")
        for emotion, count in sorted(emotion_dist.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(self.detected_emotions) * 100) if self.detected_emotions else 0
            print(f"   {emotion}: {count} ({percentage:.1f}%)")
        print("="*60 + "\n")

# ==========================================
# 4. MAIN VIDEO LOOP WITH METRICS
# ==========================================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Error: Could not open video.")
    exit()

print("🟢 Processing started... Press 'q' to quit.")

metrics = MetricsTracker()
frame_count = 0
start_time = time.time()

while True:
    frame_start = time.time()
    ret, frame = cap.read()
    if not ret: break

    frame_count += 1
    people_in_frame = 0

    # Run YOLO
    results = yolo(frame, classes=0, verbose=False, conf=0.5)
    
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        people_in_frame = len(boxes)
        
        for box in boxes:
            # Preprocess
            inference_start = time.time()
            inputs = extract_features(frame, box)
            
            if inputs:
                # Predict
                preds = model.predict(inputs, verbose=0)[0]
                inference_time = time.time() - inference_start
                metrics.add_inference_time(inference_time)
                
                idx = np.argmax(preds)
                label = EMOTIONS[idx]
                conf = preds[idx]
                
                metrics.add_emotion(label, conf)
                
                # Draw
                x1, y1, x2, y2 = map(int, box)
                color = COLORS.get(label, (255, 255, 255))
                
                # Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Label with background
                label_size = cv2.getTextSize(f"{label}", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                cv2.rectangle(frame, (x1, y1 - 30), (x1 + label_size[0], y1), color, -1)
                cv2.putText(frame, f"{label} {conf:.0%}", (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    metrics.add_person_count(people_in_frame)
    
    # Display FPS on frame
    frame_elapsed = time.time() - frame_start
    metrics.add_frame_time(frame_elapsed)
    current_fps = metrics.get_fps()
    cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"People: {people_in_frame}", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Display
    cv2.imshow('Crowd Emotion System (with Metrics)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

total_elapsed = time.time() - start_time

# Print final metrics
metrics.print_summary()
print(f"⏱️  Total Processing Time: {total_elapsed:.2f} seconds")
print(f"📹 Total Detections: {len(metrics.detected_emotions)}")