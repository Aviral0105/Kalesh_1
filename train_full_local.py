import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf
from tensorflow.keras import layers, models, Input, applications
import os
from glob import glob

# ============================================================================
# ⚙️ 1. CONFIGURATION & SETUP (UPDATE THIS PATH)
# ============================================================================
# 👉 IMPORTANT: CHANGE THIS to the absolute path where you extracted the CAER-S dataset.
# Example: r"C:\Users\YourName\Documents\Project\data\CAER_S\train"
LOCAL_DATA_DIR = r"C:\Users\avira\Downloads\archive (6)"

# --- TensorFlow/GPU Setup ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Enable GPU Memory Growth (Recommended)
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(f"✅ Local GPU Detected: {gpus[0].name}")
    except RuntimeError as e:
        print(f"Error setting up GPU: {e}")
else:
    print("⚠️ No GPU detected for TensorFlow. Training will use CPU.")

# ============================================================================
# 2. RESEARCH PROCESSOR (Data Extractor - No MediaPipe)
# ============================================================================
class ResearchProcessor:
    def __init__(self):
        print(f"🚀 Initializing YOLO...")
        self.yolo = YOLO('yolov8n.pt')
        
        self.FACE_SIZE = (48, 48)
        self.CONTEXT_SIZE = (224, 224)

    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        if frame is None: return None

        # 1. Detect Person (YOLO)
        results = self.yolo(frame, classes=0, verbose=False)
        if not results or len(results[0].boxes) == 0: return None

        # Pick largest person
        boxes = results[0].boxes.xyxy.cpu().numpy()
        areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
        idx = np.argmax(areas)
        x1, y1, x2, y2 = map(int, boxes[idx])

        # Padding for Context
        h, w = frame.shape[:2]
        pad_x, pad_y = int((x2-x1)*0.2), int((y2-y1)*0.2)
        bx1, by1 = max(0, x1-pad_x), max(0, y1-pad_y)
        bx2, by2 = min(w, x2+pad_x), min(h, y2+pad_y)
        body_crop = frame[by1:by2, bx1:bx2]
        if body_crop.size == 0: return None

        # --- STREAM 1: FACE (48x48 Grayscale) ---
        face_h = int((y2-y1)*0.25)
        face_crop = frame[y1:y1+face_h, x1:x2]
        try:
            face_gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            face_ready = cv2.resize(face_gray, self.FACE_SIZE) / 255.0
            face_ready = np.expand_dims(face_ready, axis=-1)
        except: 
            face_ready = np.zeros((48,48,1))

        # --- STREAM 2: CONTEXT (224x224 RGB) ---
        context_ready = cv2.resize(body_crop, self.CONTEXT_SIZE) / 255.0
        
        # --- STREAM 3: POSE (12-element Vector - Simplified, no MediaPipe) ---
        pose_vec = np.zeros(12)
        try:
            # Use bounding box features instead of pose landmarks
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
            pose_vec[5:] = 0  # Fill rest with zeros
        except: 
            pass
            
        return (face_ready, context_ready, pose_vec)

# ============================================================================
# 3. MULTI-STREAM GENERATOR (Feeds Data to Model)
# ============================================================================
class MultiStreamGenerator(tf.keras.utils.Sequence):
    def __init__(self, paths, labels, batch_size=32, num_classes=7, processor=None):
        super().__init__() 
        self.paths = paths
        self.labels = labels
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.processor = processor if processor else ResearchProcessor()
        self.indices = np.arange(len(paths))

    def __len__(self): 
        return int(np.ceil(len(self.paths) / self.batch_size))

    def __getitem__(self, index):
        batch_idx = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        X_f, X_c, X_p, y = [], [], [], []
        
        for i in batch_idx:
            data = self.processor.process_image(self.paths[i])
            if data:
                f, c, p = data
                X_f.append(f)
                X_c.append(c)
                X_p.append(p)
                label = np.zeros(self.num_classes)
                label[self.labels[i]] = 1
                y.append(label)
        
        if not X_f: 
            return self.__getitem__((index + 1) % self.__len__())
        
        inputs = {
            'face_input': np.array(X_f),
            'context_input': np.array(X_c),
            'pose_input': np.array(X_p)
        }
        return inputs, np.array(y)

    def on_epoch_end(self): 
        np.random.shuffle(self.indices)

# ============================================================================
# 4. DATA LOADING AND EXECUTION
# ============================================================================
if __name__ == '__main__':
    if not os.path.exists(LOCAL_DATA_DIR):
        print(f"❌ Error: Data directory not found at {LOCAL_DATA_DIR}")
        print("Please check the path defined in the CONFIGURATION section.")
        exit()

    # Find Classes
    classes = sorted([c for c in os.listdir(LOCAL_DATA_DIR) if os.path.isdir(os.path.join(LOCAL_DATA_DIR, c))])
    num_classes = len(classes)
    print(f"📂 Found {num_classes} classes: {classes}")
    
    # Function to get ALL file paths
    def get_full_data(subset_dir):
        paths, labels = [], []
        for i, cls in enumerate(classes):
            pth = os.path.join(subset_dir, cls)
            if not os.path.exists(pth):
                print(f"⚠️ Class directory not found: {pth}")
                continue
            # Use glob to find all images
            files = glob(f"{pth}/*.png") + glob(f"{pth}/*.jpg")
            paths.extend(files)
            labels.extend([i]*len(files))
        return paths, labels

    # Load Full Training and Test Paths
    train_paths, train_labels = get_full_data(LOCAL_DATA_DIR)
    test_dir = LOCAL_DATA_DIR.replace('train', 'test')
    test_paths, test_labels = get_full_data(test_dir)

    if len(train_paths) == 0:
        print(f"❌ No training images found in {LOCAL_DATA_DIR}")
        exit()

    print(f"✅ Found {len(train_paths)} training images.")
    print(f"✅ Found {len(test_paths)} test images.")
    
    # Initialize Processor Once
    processor = ResearchProcessor()
    
    # Create Generators
    # Use larger batch size for faster processing of the full dataset
    train_gen = MultiStreamGenerator(train_paths, train_labels, batch_size=64, num_classes=num_classes, processor=processor)
    test_gen = MultiStreamGenerator(test_paths, test_labels, batch_size=64, num_classes=num_classes, processor=processor)

    # --- BUILD MODEL ---
    def build_fusion_model(num_classes=7):
        input_face = Input(shape=(48, 48, 1), name='face_input')
        x1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_face)
        x1 = layers.MaxPooling2D((2, 2))(x1)
        x1 = layers.Flatten()(x1)
        out_face = layers.Dense(64, activation='relu')(x1)

        input_context = Input(shape=(224, 224, 3), name='context_input')
        base_cnn = applications.MobileNetV2(weights='imagenet', include_top=False, input_tensor=input_context)
        base_cnn.trainable = False 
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

    # Compile and Train
    model = build_fusion_model(num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    print("\n🔥 Starting Training on FULL DATASET...")
    if not os.path.exists('models'): 
        os.makedirs('models')
    
    history = model.fit(
        train_gen,
        validation_data=test_gen,
        epochs=10, 
        callbacks=[tf.keras.callbacks.ModelCheckpoint('models/fusion_model_full.keras', save_best_only=True)]
    )

    model.save('models/fusion_model_full.keras')
    print("💾 Model Saved to models/fusion_model_full.keras")