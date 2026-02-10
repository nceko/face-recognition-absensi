import cv2
from utils import load_label_map
import time

MODEL_PATH = "model/face_model.yml"
LABEL_MAP_PATH = "model/label_map.pkl"

model = cv2.face.LBPHFaceRecognizer_create()
model.read(MODEL_PATH)
label_map = load_label_map(LABEL_MAP_PATH)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
time.sleep(1.5)
print("🎥 Kamera aktif (ESC untuk keluar)")
print("Camera opened:", cap.isOpened())

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("⚠️ Frame kosong, menunggu kamera...")
        time.sleep(0.1)
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        label, confidence = model.predict(roi)
        name = label_map.get(label, "Unknown")
        if confidence > 70:
            name = "Unknown"
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"{name} ({confidence:.1f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
