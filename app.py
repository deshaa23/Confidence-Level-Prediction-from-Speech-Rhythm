import streamlit as st
import numpy as np
import librosa
import joblib
from tensorflow.keras.models import load_model
from streamlit_mic_recorder import mic_recorder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Speech Confidence Analyzer", layout="centered")
st.title("Speech Confidence Analyzer")
st.write("Analyze vocal confidence, clarity, and delivery using AI and speech features.")

# ---------------- LOAD MODEL ----------------
model = load_model("model.h5")

# ---------------- FEATURE EXTRACTION ----------------
def extract_features(y, sr):
    # MFCCs (40)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc.T, axis=0)

    # Pitch
    pitch = np.nanmean(librosa.yin(y, fmin=50, fmax=300))
    pitch = 0.0 if np.isnan(pitch) else pitch

    # Energy
    rms = np.mean(librosa.feature.rms(y=y))

    # Zero Crossing Rate
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    # Total = 40 + 3 = 43
    return np.hstack([mfcc_mean, pitch, rms, zcr])

# ---------------- SPEECH ANALYSIS ----------------
def analyze_speech(y, sr):
    duration = librosa.get_duration(y=y, sr=sr)

    pitch = np.nanmean(librosa.yin(y, fmin=50, fmax=300))
    pitch = 0.0 if np.isnan(pitch) else pitch

    rms = np.mean(librosa.feature.rms(y=y))

    intervals = librosa.effects.split(y, top_db=25)
    voiced = sum(end - start for start, end in intervals)

    pause_ratio = 1 - (voiced / max(len(y), 1))
    speech_rate = voiced / (sr * max(duration, 0.1))

    return pitch, rms, pause_ratio, speech_rate

# ---------------- AUDIO LOADERS ----------------
def load_audio_from_file(file):
    return librosa.load(file, sr=None)

def load_audio_from_bytes(audio_bytes, sample_rate):
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return audio_np, sample_rate

# ---------------- INPUT ----------------
st.subheader("Choose Input Method")

input_method = st.radio(
    "Select audio source:",
    ["🎙️ Record using microphone", "📂 Upload audio file"]
)

y, sr = None, None

if input_method == "🎙️ Record using microphone":
    audio = mic_recorder("Start Recording", "Stop Recording", key="rec")
    if audio:
        y, sr = load_audio_from_bytes(audio["bytes"], audio["sample_rate"])
else:
    uploaded_file = st.file_uploader("Upload audio (.wav or .mp3)", type=["wav", "mp3"])
    if uploaded_file:
        y, sr = load_audio_from_file(uploaded_file)

# ---------------- CONFIDENCE RULE ENGINE ----------------
def compute_confidence_from_features(pitch, rms, pause_ratio, speech_rate):
    score = 0

    # Pitch
    score += 0.25 if pitch > 140 else 0.18 if pitch > 120 else 0.1

    # Energy
    score += 0.25 if rms > 0.03 else 0.18 if rms > 0.02 else 0.1

    # Pauses
    score += 0.25 if pause_ratio < 0.25 else 0.18 if pause_ratio < 0.4 else 0.1

    # Speed
    score += 0.25 if 0.9 <= speech_rate <= 1.4 else 0.15

    return min(score, 1.0)

# ---------------- ANALYSIS ----------------
if y is not None and sr is not None:

    pitch, rms, pause_ratio, speech_rate = analyze_speech(y, sr)

    feature_confidence = compute_confidence_from_features(
        pitch, rms, pause_ratio, speech_rate
    )

    features = extract_features(y, sr).reshape(1, -1)
    model_confidence = float(np.clip(model.predict(features)[0][0], 0, 1))

    confidence = round(0.7 * feature_confidence + 0.3 * model_confidence, 2)
    confidence_percent = int(confidence * 100)

    # ---------------- RESULTS ----------------
    st.subheader(f"📊 Confidence Score: {confidence_percent}%")
    st.progress(confidence)

    if confidence < 0.4:
        st.error("Overall Confidence Level: LOW")
    elif confidence < 0.7:
        st.warning("Overall Confidence Level: MEDIUM")
    else:
        st.success("Overall Confidence Level: HIGH")

    # ---------------- IMPROVEMENT REPORT ----------------
    st.subheader("Personalized Improvement Report")

    issues = []

    if pitch < 110:
        issues.append(("Pitch", "Your pitch is very low. Try adding vocal variation and stressing key words."))
    elif pitch < 130:
        issues.append(("Pitch", "Your pitch is slightly low. Expressive intonation will help."))

    if rms < 0.015:
        issues.append(("Energy", "Your voice energy is low. Speak louder with stronger breath support."))
    elif rms < 0.025:
        issues.append(("Energy", "Your energy is moderate. Slightly more power will improve impact."))

    if pause_ratio > 0.5:
        issues.append(("Fluency", "Frequent pauses detected. Practice smoother, continuous speech."))
    elif pause_ratio > 0.35:
        issues.append(("Fluency", "Some unnecessary pauses noticed. Improve flow between sentences."))

    if speech_rate < 0.7:
        issues.append(("Speed", "You are speaking slowly. Increase pace slightly for better engagement."))
    elif speech_rate > 1.6:
        issues.append(("Speed", "You are speaking very fast. Slow down for clarity."))

    if issues:
        for title, text in issues[:3]:
            st.write(f"• **{title}:** {text}")
    else:
        st.success("Excellent balance across pitch, energy, pace, and fluency.")

    # ---------------- PRACTICE FOCUS ----------------
    st.subheader("Focus for Next Practice Session")

    if issues:
        st.write("Focus on:", issues[0][0])
    else:
        st.write("Maintain your current speaking style and practice longer speeches.")
