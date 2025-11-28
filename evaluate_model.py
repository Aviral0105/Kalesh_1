import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Input, applications
from ultralytics import YOLO
import mediapipe as mp
from glob import glob
import time
import torch
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ============================================================================
# ⚙️ 1. CONFIGURATION (CHECK THESE PATHS)
# ============================================================================
# ⚠️ Update this path to the location of your trained model file
MODEL_PATH = "models/fusion_model_full.keras" 

# ⚠️ Update this path to the root of your CAER-S test data
# This is where your 'Angry', 'Disgust', etc., test folders should be.
LOCAL_TEST_DATA_ROOT = r"data/CAER_S/test" 

# --- SAMPLING RATE ---
TEST_SAMPLES_PER_CLASS = 500 # The number of images to test for EACH emotion (500 * 7 = 3500 total)

# ============================================================================
# 2. HELPER FUNCTIONS (Essential for Model/Data Loading)
# ============================================================================
# --- ARCHITECTURE (Must match training script exactly) ---
def build_fusion_model(num_classes=7):
    # This architecture is defined exactly as it was in the training step
    input_face = Input(shape=(48, 48, 1), name='face_input')
    x1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_face)
    x1 = layers.MaxPooling2D((2, 2))(x1)
    x1 = layers.Flatten()(x1)
    out_face = layers.Dense(64, activation='relu')(x1)

    input_context = Input(shape=(224, 224, 3), name='context_input')
    base_cnn = applications.MobileNetV2(weights=None, include_top=False, input_tensor=input_context)
    x2 = layers.GlobalAveragePooling2D()(base_cnn.output)
    out_context = layers.Dense(64, activation='relu')(x2)

    input_pose = Input(shape=(12,), name='pose_input')
    x3 = layers.Dense(32, activation='relu')(input_pose)
    out_pose = layers.Dense(16, activation='relu')(x3)

    combined = layers.concatenate([out_face, out_context, out_pose])
    attention = layers.Dense(1, activation='sigmoid')(combined)
    weighted = layers.Multiply()([combined, attention])

    z = layers.Dense(128, activation='relu')(weighted)
    output = layers.Dense(num_classes, activation='softmax')(z)
    return models.Model(inputs=[input_face, input_context, input_pose], outputs=output)

# --- RESEARCH PROCESSOR (Feature Extractor) ---
class ResearchProcessor:
    def __init__(self):
        # Set device for YOLO detection
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        self.yolo = YOLO('yolov8n.pt')
        self.mp_pose = mp.solutions.pose
        self.pose_estimator = self.mp_pose.Pose(static_image_mode=True, model_complexity=0)
        
    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        if frame is None: return None
        
        # 1. Detect Person (YOLO)
        results = self.yolo(frame, classes=0, verbose=False, device=self.device)
        if not results or len(results[0].boxes) == 0: return None
        
        # Find the first face to crop
        box = results[0].boxes.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, box)
        
        # Simplified Cropping
        face_h = int((y2-y1)*0.25)
        face_crop = frame[y1:y1+face_h, x1:x2]
        body_crop = frame[y1:y2, x1:x2] 
        
        if face_crop.size == 0 or body_crop.size == 0: return None

        # --- Extract Inputs ---
        face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        face_ready = cv2.resize(face_gray, (48, 48)) / 255.0
        face_input = np.expand_dims(np.expand_dims(face_ready, axis=-1), axis=0)
        
        context_ready = cv2.resize(body_crop, (224, 224)) / 255.0
        context_input = np.expand_dims(context_ready, axis=0)
        
        pose_vec = np.zeros(12) 
        pose_input = np.expand_dims(pose_vec, axis=0)

        return {'face_input': face_input.astype(np.float32), 
                'context_input': context_input.astype(np.float32), 
                'pose_input': pose_input.astype(np.float32)}

# ============================================================================
# 3. MAIN EVALUATION LOGIC
# ============================================================================
if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ERROR: Model file not found at {MODEL_PATH}")
        exit()

    # --- Load Class Names ---
    classes = sorted([d for d in os.listdir(LOCAL_TEST_DATA_ROOT) if os.path.isdir(os.path.join(LOCAL_TEST_DATA_ROOT, d))])
    
    # 1. Load Model (CPU/GPU)
    model = build_fusion_model(len(classes))
    model.load_weights(MODEL_PATH)
    
    # 2. Prepare Data (Random Sampling)
    y_true_final, y_pred_final, inference_times = [], [], []
    processor = ResearchProcessor()
    
    print(f"🔬 Preparing to sample {TEST_SAMPLES_PER_CLASS} images per class...")
    
    for class_index, class_name in enumerate(classes):
        class_dir = os.path.join(LOCAL_TEST_DATA_ROOT, class_name)
        # Get all images for this class
        all_images = glob(f"{class_dir}/*.png") + glob(f"{class_dir}/*.jpg")
        
        # Randomly shuffle and select the subset
        np.random.shuffle(all_images)
        sampled_paths = all_images[:TEST_SAMPLES_PER_CLASS]
        
        print(f"   Evaluating {class_name}: {len(sampled_paths)} samples.")

        for path in tqdm(sampled_paths):
            start_time = time.time()
            inputs = processor.process_image(path)
            
            if inputs:
                # Predict
                preds = model.predict(inputs, verbose=0)[0]
                
                # Store results
                y_true_final.append(class_index)
                y_pred = np.argmax(preds)
                y_pred_final.append(y_pred)
                inference_times.append((time.time() - start_time) * 1000)

    # 3. Final Metrics Calculation
    print("\n" + "="*50)
    print(f"🏆 FINAL RESEARCH METRICS (Total Samples: {len(y_true_final)})")
    print("="*50)

    if not y_true_final:
        print("❌ No valid samples processed for final report.")
    else:
        # Accuracy
        acc = accuracy_score(y_true_final, y_pred_final)
        print(f"Overall Accuracy: {acc * 100:.2f}%")

        # F1-Score (Detailed Breakdown)
        print("\nClassification Report (Precision, Recall, F1-Score):")
        print(classification_report(y_true_final, y_pred_final, target_names=classes, zero_division=0))

        # Inference Time
        avg_time = np.mean(inference_times)
        print(f"\n⚡ Average Inference Time per Sample: {avg_time:.2f} milliseconds")
        print(f"⚡ Model Speed (Theoretical): {1000/avg_time:.1f} FPS")
    
    print("="*50)