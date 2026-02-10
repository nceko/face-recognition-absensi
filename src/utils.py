import cv2
import os
import pickle

def load_dataset(dataset_path):
    faces = []
    labels = []
    label_map = {}
    current_label = 0

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    for person_name in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_path):
            continue

        label_map[current_label] = person_name
        print(f"👤 {person_name} -> label {current_label}")

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            detected_faces = face_detector.detectMultiScale(img, 1.3, 5)

            if len(detected_faces) == 0:
                print(f"⚠️ Wajah tidak terdeteksi: {img_path}")
                continue

            for (x, y, w, h) in detected_faces:
                face = img[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))  # 🔥 WAJIB
                faces.append(face)
                labels.append(current_label)

        current_label += 1

    return faces, labels, label_map


def save_label_map(label_map, path):
    with open(path, "wb") as f:
        pickle.dump(label_map, f)


def load_label_map(path):
    with open(path, "rb") as f:
        return pickle.load(f)
