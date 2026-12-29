"""MediaPipe hand + body tracking, and drawing the tracked skeleton."""
import urllib.request

import cv2
import mediapipe as mp

from config import HAND_MODEL_URL, MODEL_DIR, POSE_MODEL_URL

ARM_IDS = [11, 12, 13, 14, 15, 16]  # left/right shoulder, elbow, wrist in MediaPipe Pose
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]
ARM_LINKS = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]


def ensure_models():
    paths = {}
    for name, url in (("hand_landmarker.task", HAND_MODEL_URL), ("pose_landmarker_lite.task", POSE_MODEL_URL)):
        path = MODEL_DIR / name
        if not path.exists():
            print(f"Downloading {name} (one time only)...")
            urllib.request.urlretrieve(url, path)
        paths[name] = str(path)
    return paths


class Tracker:
    """Finds both hands and the arms in a frame. mode is 'video' (webcam) or 'image' (uploads)."""

    def __init__(self, mode="video"):
        paths = ensure_models()
        vision = mp.tasks.vision
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        self.mode = mode
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=paths["hand_landmarker.task"]),
            running_mode=running, num_hands=2,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=paths["pose_landmarker_lite.task"]),
            running_mode=running))
        self._last_ts = -1

    def detect(self, rgb, timestamp_ms=None):
        """rgb: an RGB image (already mirrored like a selfie). Returns right, left, arms."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "video":
            ts = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = ts
            hres = self.hands.detect_for_video(image, ts)
            pres = self.pose.detect_for_video(image, ts)
        else:
            hres = self.hands.detect(image)
            pres = self.pose.detect(image)
        found = {"Right": None, "Left": None}
        for points, side in zip(hres.hand_landmarks, hres.handedness):
            xy = [(p.x, p.y) for p in points]
            key = side[0].category_name if side[0].category_name in found else "Right"
            if found[key] is not None:              # both labelled the same: use the free slot
                key = "Left" if key == "Right" else "Right"
            found[key] = xy
        right, left = found["Right"], found["Left"]
        arms = None
        if pres.pose_landmarks:
            lm = pres.pose_landmarks[0]
            arms = [(lm[i].x, lm[i].y) for i in ARM_IDS]
        return right, left, arms

    def close(self):
        self.hands.close()
        self.pose.close()


def draw_skeleton(frame, right, left, arms):
    h, w = frame.shape[:2]
    to_px = lambda p: (int(p[0] * w), int(p[1] * h))
    if arms is not None:
        pts = [to_px(p) for p in arms]
        for a, b in ARM_LINKS:
            cv2.line(frame, pts[a], pts[b], (184, 163, 148), 3, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 6, (240, 232, 226), -1, cv2.LINE_AA)
    for hand, colour in ((right, (212, 234, 94)), (left, (191, 212, 45))):
        if hand is None:
            continue
        pts = [to_px(p) for p in hand]
        for a, b in HAND_LINKS:
            cv2.line(frame, pts[a], pts[b], colour, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 4, (116, 186, 253), -1, cv2.LINE_AA)
    return frame
