import os
import numpy as np
import librosa
import joblib
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# -------- Feature Extraction --------
def extract_model_features(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    pitch = np.nanmean(librosa.yin(y, fmin=50, fmax=300))
    if np.isnan(pitch):
        pitch = 0.0

    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    return np.hstack([mfcc_mean, pitch, rms, zcr])


# -------- Load Dataset --------
X = []
y_labels = []

dataset_path = "data"

for label, folder in enumerate(["not_confident", "confident"]):
    folder_path = os.path.join(dataset_path, folder)

    if not os.path.exists(folder_path):
        print(f"❌ Folder missing: {folder_path}")
        exit()

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        audio, sr = librosa.load(file_path, sr=None)

        features = extract_model_features(audio, sr)
        X.append(features)
        y_labels.append(label)

X = np.array(X)
y_labels = np.array(y_labels)

print("Training feature shape:", X.shape)

if len(X) == 0:
    print("❌ No data found. Check dataset folders.")
    exit()


# -------- Scale Features --------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "scaler.pkl")
print("✅ scaler.pkl saved")


# -------- Build Model --------
model = Sequential([
    Dense(64, activation="relu", input_shape=(X_scaled.shape[1],)),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(X_scaled, y_labels, epochs=200, batch_size=16)

model.save("model.h5")
print("✅ model.h5 saved successfully")
