import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data_loader import load_dataset
from src.config import EMOTION_LABELS

MODEL_PATH = "models/svm_emotion_model.pkl"
SCALER_PATH = "models/scaler.pkl"

def evaluate_model():
    print("Loading dataset...")
    _, X_test, _, y_test = load_dataset()

    print("Loading scaler and model...")
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    X_test = scaler.transform(X_test)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nOverall Accuracy: {acc:.4f}")

    print("\nClassification Report:\n")
    print(classification_report(
        y_test,
        y_pred,
        target_names=list(EMOTION_LABELS.keys())
    ))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_LABELS.keys(),
        yticklabels=EMOTION_LABELS.keys()
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    class_accuracy = cm.diagonal() / cm.sum(axis=1)

    plt.figure(figsize=(8, 4))
    plt.bar(EMOTION_LABELS.keys(), class_accuracy)
    plt.ylabel("Accuracy")
    plt.xlabel("Emotion")
    plt.title("Per-Class Accuracy")
    plt.ylim(0, 1)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    evaluate_model()
