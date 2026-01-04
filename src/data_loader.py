import os, glob
import cv2
import hashlib
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter
from src.config import DATASET_PATH, TEST_SPLIT, RANDOM_STATE, EMOTION_LABELS, IMAGE_SIZE
from src.lbp import lbp_histogram

def get_cache_paths(DATASET_PATH):
    """Generate unique cache file paths based on the dataset path."""
    dataset_id = os.path.basename(DATASET_PATH)
    cache_dir = 'cache'
    os.makedirs(cache_dir, exist_ok=True)
    return (
        os.path.join(cache_dir, f'X_lbp_{dataset_id}.npy'),
        os.path.join(cache_dir, f'y_lbp_{dataset_id}.npy')
    )

def detect_and_crop(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3)

    if len(faces) == 0:
        h, w = gray.shape
        cx, cy = w // 2, h // 2
        half_w, half_h = IMAGE_SIZE[0] // 2, IMAGE_SIZE[1] // 2
        if cx - half_w < 0 or cy - half_h < 0 or cx + half_w > w or cy + half_h > h:
            return None
        return gray[cy - half_h:cy + half_h, cx - half_w:cx + half_w]
    
    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
    face = gray[y:y+h, x:x+w]
    return cv2.resize(face, IMAGE_SIZE)

def load_dataset(force_reload=False):
    CACHE_X, CACHE_y = get_cache_paths(DATASET_PATH)
    if not force_reload and os.path.exists(CACHE_X) and os.path.exists(CACHE_y):
        print(f"Loading cached dataset for {DATASET_PATH}...")
        X = np.load(CACHE_X)
        y = np.load(CACHE_y)
    else:
        print(f"Extracting features from dataset {DATASET_PATH}...")
        features, labels = [], []
        total = 0
        failed_load = 0
        no_face = 0
        lbp_errors = 0

        for emo, idx in EMOTION_LABELS.items():
            folder = os.path.join(DATASET_PATH, emo)
            files = glob.glob(os.path.join(folder, '*'))

            for fp in files:
                img = cv2.imread(fp)
                if img is None:
                    failed_load += 1
                    continue

                face = detect_and_crop(img)
                if face is None:
                    no_face += 1
                    continue

                try:
                    feat = lbp_histogram(face)
                    features.append(feat)
                    labels.append(idx)
                    total += 1
                except Exception as e:
                    lbp_errors += 1
                    continue

                if total % 1000 == 0:
                    print(f"Processed {total} images...")
        X = np.array(features, dtype=np.float32)
        y = np.array(labels, dtype=np.int32)
        class_counts = Counter(y)
        print("Class distribution:")
        for idx, count in class_counts.items():
            emotion = [k for k, v in EMOTION_LABELS.items() if v == idx][0]
        os.makedirs('cache', exist_ok=True)
        np.save(CACHE_X, X)
        np.save(CACHE_y, y)

        print(f"\nFinished processing:")
        print(f"Total used:      {total}")
        print(f"Failed to load:  {failed_load}")
        print(f"No face found:   {no_face}")
        print(f"LBP errors:      {lbp_errors}")
        print(f"Saved cache:     cache/X_lbp.npy, cache/y_lbp.npy")

    return train_test_split(X, y, test_size=TEST_SPLIT, stratify=y, random_state=RANDOM_STATE)
