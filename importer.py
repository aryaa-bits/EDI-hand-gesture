"""Turn video files of ISL signs into takes (one video = one take).

Use it from the Record page ("Import video files"), or for a whole folder:
    python importer.py "C:\\path\\to\\videos"
where the folder holds one sub-folder per sign, e.g. videos\\HELLO\\take1.mp4,
or files named after the sign, e.g. videos\\HELLO_1.mp4, videos\\A.mp4.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import model
from config import SIGNS, sign_from_folder
from features import frame_vector
from landmarks import Tracker

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".webm", ".mkv"}


def video_to_take(path, tracker, mirror=True, fps=15):
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(src_fps / fps))
    frames, clip, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            if mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame, (640, int(h * 640 / w)))
            right, left, arms = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(frame_vector(right, left, arms))
            ok2, buf = cv2.imencode(".jpg", cv2.resize(frame, (320, 240)), [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok2:
                clip.append(buf.tobytes())
        i += 1
    cap.release()
    return np.array(frames), clip


def import_files(sign, paths, tracker=None):
    own = tracker is None
    tracker = tracker or Tracker("image")
    saved, failed = 0, []
    try:
        for p in paths:
            frames, clip = video_to_take(p, tracker)
            hands_seen = float((frames[:, -2:].max(axis=1) > 0).mean()) if len(frames) else 0.0
            if len(frames) < 5 or hands_seen < 0.5:
                failed.append(Path(p).name)
                continue
            model.save_take(sign, frames, clip)
            saved += 1
    finally:
        if own:
            tracker.close()
    return saved, failed


def import_folder(root):
    root = Path(root)
    groups = {}
    for p in root.rglob("*"):
        if p.suffix.lower() not in VIDEO_TYPES:
            continue
        label = sign_from_folder(p.parent.name) if p.parent != root else sign_from_folder(p.stem.split("_")[0])
        groups.setdefault(label, []).append(p)
    tracker = Tracker("image")
    for label, paths in sorted(groups.items()):
        if label not in SIGNS:
            print(f"Skipping {label}: not in the sign list in config.py")
            continue
        saved, failed = import_files(label, paths, tracker)
        print(f"{label}: saved {saved} takes" + (f", could not see hands in {failed}" if failed else ""))
    tracker.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        import_folder(sys.argv[1])
