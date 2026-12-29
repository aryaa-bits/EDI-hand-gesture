"""Your ISL dataset, training the recogniser, and using it.

Each take is saved as dataset/<SIGN>/take_XXX.npy: one row of numbers per video
frame (see features.py). One short clip per sign is kept as clip.pkl so
"Text to sign" can play your own recording of it.
"""
import pickle
import threading
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (CLASSIFIER_PATH, DATA_DIR, MIN_TAKES_TO_TRAIN, PERSONAL_DIR, SIGNS,
                    folder_name, sign_from_folder)
from features import sequence_vector

# ---------------------------------------------------------------- dataset

def sign_dir(sign):
    d = DATA_DIR / folder_name(sign)
    d.mkdir(parents=True, exist_ok=True)
    return d


def take_counts():
    counts = {s: 0 for s in SIGNS}
    for d in DATA_DIR.iterdir():
        if d.is_dir():
            counts[sign_from_folder(d.name)] = len(list(d.glob("*.npy")))
    return counts


def save_take(sign, frames, clip_jpegs=None, prefix="take"):
    d = sign_dir(sign)
    n = len(list(d.glob(f"{prefix}_*.npy"))) + 1
    while (d / f"{prefix}_{n:03d}.npy").exists():
        n += 1
    np.save(d / f"{prefix}_{n:03d}.npy", np.asarray(frames, dtype=np.float32))
    if clip_jpegs and not (d / "clip.pkl").exists():
        save_clip(sign, clip_jpegs)
    return n


def delete_last_take(sign):
    takes = sorted(sign_dir(sign).glob("take_*.npy"))
    if takes:
        takes[-1].unlink()
        return True
    return False


def save_clip(sign, clip_jpegs):
    with open(sign_dir(sign) / "clip.pkl", "wb") as f:
        pickle.dump(list(clip_jpegs), f)


def load_clip(sign):
    path = DATA_DIR / folder_name(sign) / "clip.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def has_clip(sign):
    return (DATA_DIR / folder_name(sign) / "clip.pkl").exists()


def load_dataset():
    X, y = [], []
    for d in sorted(DATA_DIR.iterdir()):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.npy")):
            frames = np.load(f)
            if len(frames) >= 2:
                X.append(sequence_vector(frames))
                y.append(sign_from_folder(d.name))
    return np.array(X), np.array(y)

# ---------------------------------------------------------------- training

def train():
    """Train on every sign with enough takes. Returns a short report."""
    X, y = load_dataset()
    if len(y) == 0:
        return {"ok": False, "message": "No takes recorded yet."}
    labels, counts = np.unique(y, return_counts=True)
    keep = {str(lab) for lab in labels[counts >= MIN_TAKES_TO_TRAIN]}
    skipped = sorted({str(lab) for lab in labels} - keep)
    if len(keep) < 2:
        return {"ok": False, "message": f"Need at least 2 signs with {MIN_TAKES_TO_TRAIN}+ takes each."}
    mask = np.array([lab in keep for lab in y])
    X, y = X[mask], y[mask]

    def build():
        svc = SVC(C=10, gamma="scale", class_weight="balanced")
        return make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, cv=3, ensemble=False))

    accuracy = None
    try:  # check on takes the model has not seen
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
        accuracy = float(build().fit(Xtr, ytr).score(Xte, yte))
    except ValueError:
        pass

    pipe = build().fit(X, y)
    # typical distance between neighbouring takes, used for personal answers
    Z = pipe[0].transform(X)
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)) if len(Z) <= 3000 else None
    nn_scale = float(np.median(np.sort(d, axis=1)[:, 1])) if d is not None else 10.0
    joblib.dump({"pipe": pipe, "labels": sorted(keep), "nn_scale": nn_scale,
                 "trained_at": time.strftime("%Y-%m-%d %H:%M")}, CLASSIFIER_PATH)
    return {"ok": True, "signs": sorted(keep), "skipped": skipped, "accuracy": accuracy,
            "takes": int(len(y))}

# ---------------------------------------------------------------- recognising

class Recognizer:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.memory_X, self.memory_y = [], []
        self.reload()

    def reload(self):
        with self.lock:
            self.model = joblib.load(CLASSIFIER_PATH) if CLASSIFIER_PATH.exists() else None
            self.memory_X, self.memory_y = [], []
            mem = PERSONAL_DIR / "memory.npz"
            if mem.exists():
                data = np.load(mem, allow_pickle=False)
                self.memory_X, self.memory_y = list(data["X"]), list(data["y"])

    @property
    def ready(self):
        return self.model is not None

    @property
    def labels(self):
        return self.model["labels"] if self.model else []

    def predict(self, frames):
        """Returns [(sign, probability), ...] best first."""
        with self.lock:
            if not self.model:
                return []
            pipe = self.model["pipe"]
            x = sequence_vector(frames)[None, :]
            probs = pipe.predict_proba(x)[0]
            ranked = sorted(zip(pipe.classes_, probs), key=lambda t: -t[1])
            if self.memory_X:  # an answer you gave earlier for a very similar hand shape wins
                z = pipe[0].transform(x)[0]
                mz = pipe[0].transform(np.array(self.memory_X))
                dist = np.sqrt(((mz - z) ** 2).sum(1))
                i = int(dist.argmin())
                if dist[i] < 0.8 * self.model["nn_scale"]:
                    chosen = str(self.memory_y[i])
                    ranked = [(chosen, 0.99)] + [(s, p) for s, p in ranked if s != chosen]
            return [(str(s), float(p)) for s, p in ranked[:3]]

    def remember(self, frames, sign):
        """Store the user's answer: used right away, and as an extra take at the next training."""
        with self.lock:
            self.memory_X.append(sequence_vector(frames))
            self.memory_y.append(sign)
            np.savez(PERSONAL_DIR / "memory.npz", X=np.array(self.memory_X), y=np.array(self.memory_y))
        save_take(sign, frames, prefix="personal")
