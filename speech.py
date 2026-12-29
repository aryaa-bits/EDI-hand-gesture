"""Offline text-to-speech (pyttsx3) and speech-to-text (Vosk)."""
import io
import json
import threading
import urllib.request
import wave
import zipfile

import numpy as np

from config import MODEL_DIR, VOSK_MODEL_NAME, VOSK_MODEL_URL

_speak_lock = threading.Lock()


def speak(text):
    """Read text aloud on the laptop speakers, without blocking the website."""
    if text:
        threading.Thread(target=_say, args=(text,), daemon=True).start()


def _say(text):
    with _speak_lock:
        try:
            try:  # Windows voices need COM started in this thread
                import comtypes
                comtypes.CoInitialize()
            except Exception:
                pass
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as err:
            print("Speech output failed:", err)


# ---------------------------------------------------------------- speech to text

_vosk_model = None


def _load_vosk():
    global _vosk_model
    if _vosk_model is None:
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        path = MODEL_DIR / VOSK_MODEL_NAME
        if not path.exists():
            print("Downloading the offline speech model (about 36 MB, one time only)...")
            data = urllib.request.urlopen(VOSK_MODEL_URL).read()
            zipfile.ZipFile(io.BytesIO(data)).extractall(MODEL_DIR)
        _vosk_model = Model(str(path))
    return _vosk_model


def _recognise(samples, rate):
    from vosk import KaldiRecognizer
    rec = KaldiRecognizer(_load_vosk(), rate)
    rec.AcceptWaveform(samples.astype(np.int16).tobytes())
    return json.loads(rec.FinalResult()).get("text", "")


def transcribe_wav(file_bytes):
    """A .wav file (any sample rate, mono or stereo, 16-bit) -> text."""
    with wave.open(io.BytesIO(file_bytes)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("Please use a 16-bit .wav file.")
        rate, channels = w.getframerate(), w.getnchannels()
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return _recognise(audio, rate)


def listen(seconds=5, rate=16000):
    """Record from the laptop microphone, then turn it into text."""
    import sounddevice as sd
    audio = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="int16")
    sd.wait()
    return _recognise(audio[:, 0], rate)
