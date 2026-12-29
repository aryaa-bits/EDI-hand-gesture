"""Settings for SignConnect. Change values here, not in the other files."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"          # your recorded ISL takes, one folder per sign
MODEL_DIR = BASE_DIR / "models"          # downloaded MediaPipe / Vosk models + trained classifier
PERSONAL_DIR = BASE_DIR / "personal"     # answers given when the app was unsure
CLASSIFIER_PATH = MODEL_DIR / "isl_classifier.joblib"

ISL_PORTAL = "https://indiansignlanguage.org/"

# ---- Signs the app knows (it can only ever output these) ----
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUMBERS = list("0123456789")
WORDS = [
    "I", "YOU", "WE", "HE", "SHE", "GO", "COME", "SCHOOL", "HOME", "HOSPITAL",
    "MARKET", "WATER", "FOOD", "WANT", "NAME", "WHAT", "WHERE", "YESTERDAY",
    "TOMORROW", "HELLO", "THANK YOU", "HELP", "BOOK", "READ", "MOTHER",
]
SIGNS = LETTERS + NUMBERS + [w for w in WORDS if w not in LETTERS]  # "I" is both a letter and a word

# ---- Recording ----
TAKES_TARGET = 20        # aim for this many takes per sign
MIN_TAKES_TO_TRAIN = 8   # signs with fewer takes are left out of training
COUNTDOWN_SECONDS = 3
RECORD_SECONDS = 2.0

# ---- Recognition ----
SEQ_LEN = 16             # every take / live window is resampled to this many frames
WINDOW_SECONDS = 1.6     # how much recent video the live recogniser looks at
PREDICT_EVERY = 0.35     # seconds between live predictions
STABLE_WINDOWS = 3       # same answer this many times in a row before it is accepted
MIN_PROB = 0.35          # below this: "not recognised" (not an ISL sign it knows)
CONFIDENT = 0.60         # at or above this, with a clear gap to 2nd place: accept
UNSURE_GAP = 0.15        # top two closer than this: ask the user which one

CAMERA_INDEX = 0         # change to 1 if you have an external webcam
FRAME_WIDTH, FRAME_HEIGHT = 640, 480

HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
VOSK_MODEL_NAME = "vosk-model-small-en-in-0.4"   # small Indian-English model, about 36 MB
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"


def folder_name(sign: str) -> str:
    return sign.replace(" ", "_")


def sign_from_folder(name: str) -> str:
    return name.replace("_", " ").upper()


for d in (DATA_DIR, MODEL_DIR, PERSONAL_DIR):
    d.mkdir(parents=True, exist_ok=True)
