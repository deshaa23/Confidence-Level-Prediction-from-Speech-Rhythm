import os
import numpy as np
import librosa
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import load_model

# Load model & scaler
model = load_model("model.h5")
scaler = joblib.load("scaler.pkl")

DATA_DIR = "data"
X, y_true = [], []

def extract_features(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    pitch = np.nanmean(librosa.yin(y, fmin=50, fmax=300))
    pitch = 0.0 if np.isnan(pitch) else pitch

    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    return np.hstack([mfcc_mean, pitch, rms, zcr])

# Load dataset
for label, folder in enumerate(["not_confident", "confident"]):
    folder_path = os.path.join(DATA_DIR, folder)
    for file in os.listdir(folder_path):
        audio, sr = librosa.load(os.path.join(folder_path, file), sr=None)
        X.append(extract_features(audio, sr))
        y_true.append(label)

X = scaler.transform(np.array(X))
y_true = np.array(y_true)

# Predictions
y_pred = (model.predict(X) > 0.5).astype(int)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Confident", "Confident"]
)

disp.plot(cmap="Blues")
plt.title("Confusion Matrix – Speech Confidence Model")
plt.show()
