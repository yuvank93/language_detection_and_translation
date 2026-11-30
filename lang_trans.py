import streamlit as st
import joblib
import tempfile
import os
import wave
import json
from vosk import Model, KaldiRecognizer
from deep_translator import GoogleTranslator

# -----------------------------
# Load your trained language detection model
# -----------------------------
model = joblib.load("lang_pred_model.pkl")

language_map = {
    'pt': 'Portuguese', 'bg': 'Bulgarian', 'zh': 'Chinese',
    'th': 'Thai', 'ru': 'Russian', 'es': 'Spanish',
    'en': 'English', 'fr': 'French', 'de': 'German',
    'hi': 'Hindi', 'it': 'Italian', 'ja': 'Japanese',
    'ko': 'Korean'
}

# -----------------------------
# Load Vosk model (offline speech recognition)
# -----------------------------
vosk_model = Model(r"C:\Users\yuvank10\vosk-model-small-en-us-0.15")

def recognize_speech(audio_file):
    """Recognize speech from audio input using Vosk"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
            tmp_wav.write(audio_file.read())
            tmp_path = tmp_wav.name

        wf = wave.open(tmp_path, "rb")
        params = wf.getparams()
        st.write(f"Audio info: {params.nchannels} channels, {params.framerate} Hz, {params.sampwidth} bytes/sample")

        rec = KaldiRecognizer(vosk_model, wf.getframerate())
        rec.SetWords(True)

        text = ""
        frame_count = 0
        while True:
            data = wf.readframes(4000)
            frame_count += len(data)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                text += result.get("text", "") + " "
        final_result = json.loads(rec.FinalResult())
        text += final_result.get("text", "")

        wf.close()
        os.unlink(tmp_path)

        st.write(f"Processed {frame_count} bytes of audio")
        return text.strip() if text.strip() else "No speech detected."

    except Exception as e:
        return f"Recognition error: {e}"

def detect_language_with_model(text):
    """Detect language using ONLY lang_pred_model.pkl"""
    try:
        lang_code = model.predict([text])[0]
        return lang_code, language_map.get(lang_code, "Unknown")
    except:
        return None, "Detection failed"

def translate_text(text, target_lang="en"):
    """Translate text to target language"""
    try:
        translated = GoogleTranslator(source="auto", target=target_lang).translate(text)
        return translated
    except Exception as e:
        return f"Translation error: {e}"

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🌍 Language Detection & Translation")
st.write("You can use **Voice Input** 🎤 or **Text Input** ⌨️")

# --- Voice Input Section ---
st.header("🎤 Voice Input")
audio_file = st.audio_input("Record your voice")

if audio_file is not None:
    st.info("Processing your voice...")
    audio_file.seek(0)
    audio_size = len(audio_file.read())
    audio_file.seek(0)
    st.write(f"Audio file size: {audio_size} bytes")
    
    if audio_size == 0:
        st.error("No audio data captured. Please check your microphone settings and try again.")
    else:
        recognized_text = recognize_speech(audio_file)

    st.subheader("📝 Recognized Speech")
    st.write(recognized_text)

    if recognized_text and "error" not in recognized_text.lower():
        # Detect language
        code, lang_name = detect_language_with_model(recognized_text)
        st.subheader("🌍 Detected Language")
        st.write(f"{lang_name} ({code})" if code else "Could not detect")

        # Translation
        target = st.selectbox("Translate voice result to", ["en", "hi", "fr", "de", "es"], key="voice_trans")
        if st.button("Translate Voice"):
            translation = translate_text(recognized_text, target)
            st.subheader("🔄 Translated Voice Text")
            st.write(translation)

# --- Text Input Section ---
st.header("⌨️ Text Input")
user_text = st.text_area("Enter text here")

if user_text:
    code, lang_name = detect_language_with_model(user_text)
    st.subheader("🌍 Detected Language")
    st.write(f"{lang_name} ({code})" if code else "Could not detect")

    target = st.selectbox("Translate text to", ["en", "hi", "fr", "de", "es"], key="text_trans")
    if st.button("Translate Text"):
        translation = translate_text(user_text, target)
        st.subheader("🔄 Translated Text")
        st.write(translation)

