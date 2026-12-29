"""The webcam loop: tracking, recording takes and live recognition.

One background thread owns the webcam. The website reads the latest frame
and status from it; it never touches the camera directly.
"""
import os
import threading
import time
import traceback
from collections import deque

import cv2
import numpy as np

import model
from config import (CAMERA_INDEX, CONFIDENT, COUNTDOWN_SECONDS, FRAME_HEIGHT, FRAME_WIDTH,
                    MIN_PROB, PREDICT_EVERY, RECORD_SECONDS, STABLE_WINDOWS, UNSURE_GAP,
                    WINDOW_SECONDS)
from features import frame_vector
from landmarks import Tracker, draw_skeleton


class CameraWorker:
    def __init__(self, recognizer, session):
        self.recognizer = recognizer
        self.session = session
        self.lock = threading.Lock()
        self.jpeg = None
        self.status = "Starting camera..."
        self.error = None
        self.history = deque(maxlen=120)          # (time, frame vector, hands visible)
        self.live = {"top": [], "message": "Show a sign"}
        self.recording = None                     # current take being recorded
        self.last_record_result = None
        self.pending = None                       # {"options": [a, b], "frames": ...} when unsure
        self.recognise_on = True
        self._stable = deque(maxlen=STABLE_WINDOWS)
        self._last_commit = None
        self._cooldown = False
        self._last_predict = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    # ------------------------------------------------------------ public actions

    def start_recording(self, sign):
        with self.lock:
            if self.recording:
                return False
            self.recording = {"sign": sign, "phase": "countdown", "t0": time.time(),
                              "frames": [], "clip": []}
            self.pending = None
            return True

    def answer(self, sign):
        """The user's choice when the app was unsure (sign=None means neither)."""
        with self.lock:
            pending, self.pending = self.pending, None
        if pending and sign:
            self.recognizer.remember(pending["frames"], sign)
            self.session.add(sign)
            self._last_commit, self._cooldown = sign, True
        self._stable.clear()

    def state(self):
        with self.lock:
            rec = None
            if self.recording:
                r = self.recording
                elapsed = time.time() - r["t0"]
                if r["phase"] == "countdown":
                    rec = {"sign": r["sign"], "phase": "countdown",
                           "seconds_left": max(0, COUNTDOWN_SECONDS - int(elapsed))}
                else:
                    rec = {"sign": r["sign"], "phase": "capture",
                           "progress": min(1.0, elapsed / RECORD_SECONDS)}
            return {"status": self.status, "error": self.error, "live": self.live,
                    "pending": self.pending["options"] if self.pending else None,
                    "recording": rec, "last_record": self.last_record_result,
                    "model_ready": self.recognizer.ready}

    def frame_jpeg(self):
        with self.lock:
            return self.jpeg

    # ------------------------------------------------------------ the loop

    def _run(self):
        try:
            tracker = Tracker("video")
        except Exception as err:
            self.error = f"Could not load hand tracking: {err}"
            self.status = self.error
            traceback.print_exc()
            return
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if not cap.isOpened():
            self.error = "No webcam found. Close other apps using the camera, or change CAMERA_INDEX in config.py."
            self.status = self.error
            return
        self.status = "Camera on"
        t_start = time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok:
                self.status = "Waiting for the webcam..."
                time.sleep(0.2)
                continue
            frame = cv2.flip(frame, 1)                       # mirror, like a selfie
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int((time.monotonic() - t_start) * 1000)
            try:
                right, left, arms = tracker.detect(rgb, ts)
            except Exception as err:
                self.status = f"Tracking error: {err}"
                continue
            now = time.time()
            vec = frame_vector(right, left, arms)
            hands = right is not None or left is not None
            self.history.append((now, vec, hands))
            draw_skeleton(frame, right, left, arms)

            if self.recording:
                self._record_step(now, vec, frame)
            elif self.recognise_on and now - self._last_predict >= PREDICT_EVERY:
                self._last_predict = now
                self._recognise(now)

            self._draw_status(frame)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with self.lock:
                    self.jpeg = buf.tobytes()

    def _record_step(self, now, vec, frame):
        r = self.recording
        elapsed = now - r["t0"]
        if r["phase"] == "countdown":
            if elapsed >= COUNTDOWN_SECONDS:
                r["phase"], r["t0"] = "capture", now
            return
        r["frames"].append(vec)
        small = cv2.resize(frame, (320, 240))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            r["clip"].append(buf.tobytes())
        if elapsed >= RECORD_SECONDS:
            frames = np.array(r["frames"])
            hands_seen = float((frames[:, -2:].max(axis=1) > 0).mean()) if len(frames) else 0.0
            if len(frames) < 5 or hands_seen < 0.5:
                result = {"sign": r["sign"], "ok": False,
                          "message": "Hands were not visible enough. Try again with your hands in view."}
            else:
                n = model.save_take(r["sign"], frames, r["clip"])
                result = {"sign": r["sign"], "ok": True, "message": f"Saved take {n} of {r['sign']}."}
            with self.lock:
                self.recording = None
                self.last_record_result = result

    def _recognise(self, now):
        window = [(v, h) for t, v, h in self.history if now - t <= WINDOW_SECONDS]
        if len(window) < 6 or sum(h for _, h in window) < 0.6 * len(window):
            self._stable.clear()
            self._cooldown = False                         # hands down: the same sign can be signed again
            self.live = {"top": [], "message": "Show a sign"}
            return
        if self.pending:
            return
        if not self.recognizer.ready:
            self.live = {"top": [], "message": "Record signs and press Train first"}
            return
        frames = np.array([v for v, _ in window])
        top = self.recognizer.predict(frames)
        if not top:
            return
        (s1, p1) = top[0]
        p2 = top[1][1] if len(top) > 1 else 0.0
        s2 = top[1][0] if len(top) > 1 else None
        if p1 < MIN_PROB:
            self._stable.clear()
            self.live = {"top": top, "message": "Not recognised as an ISL sign it knows"}
            return
        self.live = {"top": top, "message": f"{s1} ({p1:.0%})"}
        self._stable.append(s1)
        if len(self._stable) < STABLE_WINDOWS or len(set(self._stable)) != 1:
            return
        if self._cooldown and s1 == self._last_commit:
            return
        if p1 >= CONFIDENT and p1 - p2 >= UNSURE_GAP:
            self.session.add(s1)
            self._last_commit, self._cooldown = s1, True
            self._stable.clear()
        elif s2 and p2 >= 0.2 and p1 - p2 < UNSURE_GAP:
            with self.lock:
                self.pending = {"options": [s1, s2], "frames": frames}
            self._stable.clear()

    def _draw_status(self, frame):
        r = self.recording
        if r:
            if r["phase"] == "countdown":
                left = COUNTDOWN_SECONDS - int(time.time() - r["t0"])
                cv2.putText(frame, str(max(1, left)), (FRAME_WIDTH // 2 - 30, FRAME_HEIGHT // 2 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6, cv2.LINE_AA)
                text = f"Get ready: {r['sign']}"
            else:
                text = f"Recording {r['sign']}..."
                cv2.circle(frame, (24, 24), 10, (38, 38, 220), -1)
            cv2.putText(frame, text, (44, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        elif self.live.get("top"):
            cv2.putText(frame, self.live["message"], (16, FRAME_HEIGHT - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
