import cv2
import numpy as np
import os
from utils import load_dataset, save_label_map

DATASET_PATH = "../data_set"
MODEL_PATH = "../model/face_model.yml"
LABEL_MAP_PATH = "../model/label_map.pkl"

os.makedirs("model", exist_ok=True)

print("📥 Loading dataset...")
faces, labels, label_map = load_dataset(DATASET_PATH)

if len(faces) == 0:
    print("❌ Dataset kosong atau wajah tidak terdeteksi")
    exit()

print(f"✅ Total data wajah: {len(faces)}")

model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, np.array(labels))

model.save(MODEL_PATH)
save_label_map(label_map, LABEL_MAP_PATH)

print("🎉 Training selesai")
print("📁 Model disimpan di folder model/")
