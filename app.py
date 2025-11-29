# 🎶 Music Genre Classifier App (Premium UI + PCA Visualization + Working Background)
import streamlit as st
import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tempfile
import soundfile as sf
import base64

# -----------------------------------------------------------
# Add Background Image (Base64 Encoded)
# -----------------------------------------------------------
def add_bg(image_file):
    with open(image_file, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .stApp::before {{
            content: "";
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.55);
            z-index: 0;
        }}

        .stApp > * {{
            position: relative;
            z-index: 1;
        }}

        .stButton>button {{
            background: linear-gradient(90deg, #ff4b4b, #ff914d);
            color: white;
            padding: 10px 25px;
            border-radius: 10px;
            border: 0px;
            font-size: 16px;
            cursor: pointer;
        }}

        .prediction-card {{
            background: rgba(255, 255, 255, 0.2);
            padding: 22px;
            border-radius: 12px;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            box-shadow: 0px 4px 12px rgba(0,0,0,0.35);
            margin-top: 20px;
        }}

        h1, h2, h3, label {{
            color: white !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Load background
add_bg("bg.png")     # <<--- USE YOUR bg.png FILE HERE

# -----------------------------------------------------------
# Load model, scaler, encoder, PCA
# -----------------------------------------------------------
model = joblib.load(r"C:\Users\ADMIN\Desktop\AIML\AI project\genre_model.pkl")
scaler = joblib.load(r"C:\Users\ADMIN\Desktop\AIML\AI project\scaler.pkl")
label_encoder = joblib.load(r"C:\Users\ADMIN\Desktop\AIML\AI project\label_encoder.pkl")
pca_model = joblib.load(r"C:\Users\ADMIN\Desktop\AIML\AI project\pca_model.pkl")

# -----------------------------------------------------------
# Header
# -----------------------------------------------------------
st.markdown("<h1 style='text-align:center;'>🎧 AI Music Genre Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:white;'>Upload a WAV file and let AI identify its genre 🎶</p>", unsafe_allow_html=True)

# -----------------------------------------------------------
# Feature Extraction Function
# -----------------------------------------------------------
def extract_features(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
        temp.write(file.read())
        path = temp.name

    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    features = {
        "length": len(y),
        "chroma_stft_mean": np.mean(librosa.feature.chroma_stft(y=y, sr=sr)),
        "chroma_stft_var": np.var(librosa.feature.chroma_stft(y=y, sr=sr)),
        "rms_mean": np.mean(librosa.feature.rms(y=y)),
        "rms_var": np.var(librosa.feature.rms(y=y)),
        "spectral_centroid_mean": np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
        "spectral_centroid_var": np.var(librosa.feature.spectral_centroid(y=y, sr=sr)),
        "spectral_bandwidth_mean": np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        "spectral_bandwidth_var": np.var(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        "rolloff_mean": np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        "rolloff_var": np.var(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        "zero_crossing_rate_mean": np.mean(librosa.feature.zero_crossing_rate(y)),
        "zero_crossing_rate_var": np.var(librosa.feature.zero_crossing_rate(y)),
    }

    # Harmony + Perceptual
    S, _ = librosa.magphase(librosa.stft(y))
    harmony = librosa.effects.harmonic(y)
    features["harmony_mean"] = np.mean(librosa.feature.tonnetz(y=harmony, sr=sr))
    features["harmony_var"] = np.var(librosa.feature.tonnetz(y=harmony, sr=sr))
    spectral_contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    features["perceptr_mean"] = np.mean(spectral_contrast)
    features["perceptr_var"] = np.var(spectral_contrast)
    features["tempo"] = librosa.beat.tempo(y=y, sr=sr)[0]

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(20):
        features[f"mfcc{i+1}_mean"] = np.mean(mfccs[i])
        features[f"mfcc{i+1}_var"] = np.var(mfccs[i])

    return pd.DataFrame([features]), y, sr

# -----------------------------------------------------------
# File Upload
# -----------------------------------------------------------
uploaded_file = st.file_uploader("📂 Upload your WAV file", type=["wav"])

# -----------------------------------------------------------
# Logic
# -----------------------------------------------------------
if uploaded_file:

    st.audio(uploaded_file, format="audio/wav")

    with st.spinner("🎼 Extracting audio features..."):
        features, y, sr = extract_features(uploaded_file)
        features_scaled = scaler.transform(features)

    # Waveform
    st.subheader("🔊 Audio Waveform")
    fig, ax = plt.subplots(figsize=(8, 3))
    librosa.display.waveshow(y, sr=sr, color="yellow")
    st.pyplot(fig)

    # Mel Spectrogram
    st.subheader("🌈 Mel-Spectrogram")
    fig, ax = plt.subplots(figsize=(8, 3))
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, sr=sr, cmap="magma", x_axis="time", y_axis="mel")
    st.pyplot(fig)

    # Prediction
    with st.spinner("🔮 Predicting genre..."):
        idx = model.predict(features_scaled)[0]
        genre = label_encoder.inverse_transform([idx])[0]
        proba = model.predict_proba(features_scaled)[0]

    st.markdown(
        f"""
        <div class="prediction-card">
            <h2 style="text-align:center;">🎯 Predicted Genre</h2>
            <h1 style="text-align:center;">{genre.upper()}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Top-3 prediction
    st.subheader("📊 Top 3 Genre Probabilities")
    top3 = pd.DataFrame({"Genre": label_encoder.classes_, "Probability": proba}) \
        .sort_values(by="Probability", ascending=False).head(3)
    st.bar_chart(top3.set_index("Genre"))

    # PCA Visualization
    st.subheader("📈 Genre Clusters (PCA 2D Visualization)")
    try:
        full_data = joblib.load(r"C:\Users\ADMIN\Desktop\AIML\AI project\full_scaled_data.pkl")
        full_labels = joblib.load(r"C:\Users\ADMIN\Desktop\AIML\AI project\full_labels.pkl")

        X_pca = pca_model.transform(full_data)
        df = pd.DataFrame({
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "Genre": label_encoder.inverse_transform(full_labels)
        })

        fig, ax = plt.subplots(figsize=(8, 5))
        for g in df.Genre.unique():
            subset = df[df.Genre == g]
            plt.scatter(subset.PC1, subset.PC2, s=15, label=g)

        plt.title("PCA Genre Clusters")
        plt.legend(fontsize=6)
        st.pyplot(fig)

    except:
        st.warning("⚠️ PCA data missing. Save 'full_scaled_data.pkl' and 'full_labels.pkl'.")

    st.subheader("🎚 Extracted Features (Sample)")
    st.dataframe(features.T.head(12))

else:
    st.info("⬆️ Upload a WAV file to begin.")
