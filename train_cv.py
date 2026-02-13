import os
import numpy as np
import librosa
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ---------------- CONFIG ----------------
DATA_DIR = "data"
N_SPLITS = 5
RANDOM_STATE = 42
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")

# ---------------- FEATURE EXTRACTION ----------------
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    pitch = np.nanmean(librosa.yin(audio, fmin=50, fmax=300))
    if np.isnan(pitch):
        pitch = 0.0

    rms = np.mean(librosa.feature.rms(y=audio))
    zcr = np.mean(librosa.feature.zero_crossing_rate(audio))

    return np.hstack([mfcc_mean, pitch, rms, zcr])

# ---------------- LOAD DATA ----------------
X, y = [], []

for label, folder in enumerate(["not_confident", "confident"]):
    folder_path = os.path.join(DATA_DIR, folder)

    if not os.path.exists(folder_path):
        raise RuntimeError(f"Folder not found: {folder_path}")

    for file in os.listdir(folder_path):
        if file.lower().endswith(AUDIO_EXTENSIONS):
            file_path = os.path.join(folder_path, file)
            try:
                features = extract_features(file_path)
                X.append(features)
                y.append(label)
            except Exception as e:
                print(f"Skipped {file}: {e}")

X = np.array(X)
y = np.array(y)

# ---------------- SAFETY CHECK ----------------
if len(X) == 0:
    raise RuntimeError(
        "No audio samples loaded.\n"
        "Check dataset path and file extensions."
    )

print("Total samples:", X.shape[0])
print("Feature dimension:", X.shape[1])

# ---------------- STRATIFIED K-FOLD ----------------
skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

fold_accuracies = []

# ---------------- CV LOOP ----------------
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
    print(f"\n🔁 Fold {fold}/{N_SPLITS}")

    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Scale per fold (NO data leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # Fresh model for every fold
    model = Sequential([
        Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=Adam(0.0005),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=200,
        batch_size=8,
        callbacks=[early_stop],
        verbose=0
    )

    y_pred = (model.predict(X_val) > 0.5).astype(int)
    acc = accuracy_score(y_val, y_pred)

    fold_accuracies.append(acc)
    print(f"Fold {fold} Accuracy: {acc:.4f}")

# ---------------- FINAL RESULTS ----------------
mean_acc = np.mean(fold_accuracies)
std_acc = np.std(fold_accuracies)

print("\n📊 CROSS-VALIDATION SUMMARY")
print("Fold Accuracies:", np.round(fold_accuracies, 4))
print(f"Mean Accuracy: {mean_acc:.4f}")
print(f"Std Deviation: {std_acc:.4f}")
