import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ---------------- CONFIG ----------------
DATA_DIR = "data"
N_SPLITS = 5
EPOCHS = 150
BATCH_SIZE = 8

# ---------------- FEATURE EXTRACTION ----------------
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    pitch = np.nanmean(librosa.yin(y, fmin=50, fmax=300))
    pitch = 0.0 if np.isnan(pitch) else pitch

    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    return np.hstack([mfcc_mean, pitch, rms, zcr])

# ---------------- LOAD DATA ----------------
X, y = [], []

for label, folder in enumerate(["not_confident", "confident"]):
    folder_path = os.path.join(DATA_DIR, folder)

    for file in os.listdir(folder_path):
        if file.endswith((".wav", ".mp3")):
            X.append(extract_features(os.path.join(folder_path, file)))
            y.append(label)

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))
print("Feature dimension:", X.shape[1])

# ---------------- SCALE FEATURES ----------------
scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.pkl")

# ---------------- MODEL FUNCTION ----------------
def build_model(input_dim):
    model = Sequential([
        Dense(64, activation="relu", input_shape=(input_dim,)),
        Dropout(0.4),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=Adam(0.0005),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ---------------- CROSS-VALIDATION ----------------
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
cv_accuracies = []

fold = 1
for train_idx, test_idx in skf.split(X, y):
    print(f"\nTraining Fold {fold}")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = build_model(X.shape[1])

    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    _, acc = model.evaluate(X_test, y_test, verbose=0)
    cv_accuracies.append(acc)

    print(f"Fold {fold} Accuracy: {acc:.4f}")
    fold += 1

# ---------------- CV RESULTS ----------------
cv_accuracies = np.array(cv_accuracies)

print("\nCROSS-VALIDATION SUMMARY")
print("Fold Accuracies:", np.round(cv_accuracies, 4))
print("Mean Accuracy:", np.mean(cv_accuracies).round(4))
print("Std Deviation:", np.std(cv_accuracies).round(4))

# ---------------- CV ACCURACY GRAPH ----------------
plt.figure(figsize=(7, 4))
plt.plot(range(1, N_SPLITS + 1), cv_accuracies, marker="o", linewidth=2)
plt.axhline(np.mean(cv_accuracies), linestyle="--", label="Mean Accuracy")

plt.xlabel("Cross-Validation Fold")
plt.ylabel("Accuracy")
plt.title("Cross-Validation Accuracy per Fold")
plt.xticks(range(1, N_SPLITS + 1))
plt.ylim(0.5, 0.9)
plt.grid(True)
plt.legend()
plt.show()

# ---------------- FINAL MODEL TRAIN ----------------
final_model = build_model(X.shape[1])
final_model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

final_model.save("model.h5")
print("\n✅ Final model trained on full data and saved as model.h5")
