import sys
import cv2
import joblib
import numpy as np
from src.config import EMOTION_LABELS, IMAGE_SIZE
from src.lbp import lbp_histogram
from src.lbp import manual_lbp
import matplotlib.pyplot as plt
from scipy.special import softmax

def display_image_with_label(img, face_coords, label):
    x, y, w, h = face_coords
    img_copy = img.copy()
    cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(
        img_copy,
        f"Emotion: {label}",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 0, 0),
        2,
        cv2.LINE_AA
    )
    img_rgb = cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(6, 6))
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.title(f"Predicted Emotion : {label}")
    plt.show()

def predict_image(img_path, model_path='models/svm_emotion_model.pkl', scaler_path='models/scaler.pkl'):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    img = cv2.imread(img_path)
    if img is None:
        print("Error loading image.")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3)
    if len(faces) == 0:
        print("No face detected.")
        return
    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
    face = cv2.resize(gray[y:y+h, x:x+w], IMAGE_SIZE)
    lbp_img = manual_lbp(face)
    hist = np.bincount(lbp_img.ravel(), minlength=256).astype(np.float32)
    hist /= (hist.sum() + 1e-6)
    plt.figure(figsize=(8,4))
    plt.bar(range(256), hist)
    plt.title("Global LBP Histogram (0-255)")
    plt.xlabel("LBP Code")
    plt.ylabel("Normalized Frequency")
    plt.show()
    features = lbp_histogram(face).reshape(1, -1)
    features = scaler.transform(features)
    pred_idx = model.predict(features)[0]
    label = {v: k for k, v in EMOTION_LABELS.items()}[pred_idx]
    print("Predicted Emotion:", label)
    display_image_with_label(img, (x, y, w, h), label)

if __name__ == "__main__":
    predict_image("data/testing/surprise.jpg")