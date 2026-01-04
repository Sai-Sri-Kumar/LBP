import os
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import shuffle

from src.data_loader import load_dataset
from src.config import EMOTION_LABELS

MODEL_PATH = "models/svm_emotion_model.pkl"
SCALER_PATH = "models/scaler.pkl"

def compute_balanced_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    return dict(zip(classes, weights))

def load_or_create_scaler(X_train):
    if os.path.exists(SCALER_PATH):
        print("Loading existing scaler...")
        scaler = joblib.load(SCALER_PATH)
    else:
        print("Fitting new scaler...")
        scaler = StandardScaler()
        scaler.fit(X_train)
        joblib.dump(scaler, SCALER_PATH)
        print("Scaler saved.")
    return scaler

def load_or_create_model(X_train, y_train):
    classes = np.unique(y_train)

    if os.path.exists(MODEL_PATH):
        print("Loading existing model for fine-tuning...")
        model = joblib.load(MODEL_PATH)
        is_new = False
    else:
        print("Creating new model...")
        model = SGDClassifier(loss='hinge', alpha=1e-4, max_iter=1, warm_start=True)
        is_new = True
        # compute class weights manually
        class_weights = compute_balanced_weights(y_train)
        model.set_params(class_weight=class_weights)
        model.partial_fit(X_train, y_train, classes=classes)

    return model, is_new

def train_and_evaluate(use_cache=True):
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_dataset()
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Scale features
    scaler = load_or_create_scaler(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    # Load or create model
    model, is_new = load_or_create_model(X_train, y_train)

    print("Training model...")
    start_time = time.time()

    for epoch in range(10):
        X_train, y_train = shuffle(X_train, y_train, random_state=epoch)
        model.partial_fit(X_train, y_train)
        print(f"Epoch {epoch + 1}/10 done.")

    end_time = time.time()
    print(f"Training completed in {round(end_time - start_time, 2)} seconds.")

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=list(EMOTION_LABELS.keys())))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=EMOTION_LABELS.keys(), yticklabels=EMOTION_LABELS.keys())
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

def main():
    train_and_evaluate(use_cache=False)  # set to False if using new dataset

if __name__ == "__main__":
    main()
