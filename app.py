"""SignConnect: run this file, then open http://127.0.0.1:5000 in your browser."""
import random
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

import model
import speech
from camera import CameraWorker
from config import (ISL_PORTAL, LETTERS, MIN_TAKES_TO_TRAIN, NUMBERS, SIGNS, TAKES_TARGET, WORDS)
from grammar import to_isl_order
from session import SignSession

app = Flask(__name__)
recognizer = model.Recognizer()
session = SignSession()
camera = CameraWorker(recognizer, session)
training = {"running": False, "result": None}


@app.context_processor
def shared():
    return {"portal": ISL_PORTAL}


# ---------------------------------------------------------------- pages

@app.route("/")
def home():
    return render_template("index.html", page="home")


@app.route("/practice")
def practice():
    return render_template("practice.html", page="practice")


@app.route("/text")
def text_page():
    return render_template("text.html", page="text")


@app.route("/record")
def record_page():
    groups = {"Letters": LETTERS, "Numbers": NUMBERS, "Words": [w for w in WORDS if w not in LETTERS]}
    return render_template("record.html", page="record", groups=groups, target=TAKES_TARGET,
                           min_takes=MIN_TAKES_TO_TRAIN)


@app.route("/quiz")
def quiz_page():
    return render_template("quiz.html", page="quiz")


# ---------------------------------------------------------------- video

@app.route("/video_feed")
def video_feed():
    def stream():
        while True:
            jpg = camera.frame_jpeg()
            if jpg is None:
                jpg = placeholder("Starting camera..." if not camera.error else "Camera problem - see the page")
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1 / 20)
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/clip/<path:sign>")
def clip(sign):
    """Plays your recorded clip of a sign once (used by Text to sign)."""
    frames = model.load_clip(sign.upper())

    def stream():
        if not frames:
            jpg = placeholder(f"No clip recorded for {sign.upper()}")
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            return
        for jpg in frames:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1 / 15)
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


def placeholder(text):
    img = np.full((240, 320, 3), 34, dtype=np.uint8)
    cv2.putText(img, text[:34], (12, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


# ---------------------------------------------------------------- recognition API

@app.route("/api/state")
def api_state():
    data = camera.state()
    data.update(session.snapshot())
    return jsonify(data)


@app.post("/api/answer")
def api_answer():
    camera.answer(request.json.get("sign"))
    return jsonify(ok=True)


@app.post("/api/sentence/<action>")
def api_sentence(action):
    if action == "undo":
        session.undo()
    elif action == "clear":
        session.clear()
    elif action == "space":
        session.space()
    elif action == "speak":
        speech.speak(session.snapshot()["english"])
    return jsonify(session.snapshot())


# ---------------------------------------------------------------- recording + training

@app.route("/api/signs")
def api_signs():
    counts = model.take_counts()
    return jsonify(counts=counts, target=TAKES_TARGET, trained=recognizer.labels,
                   training=training)


@app.post("/api/record")
def api_record():
    sign = request.json.get("sign", "").upper()
    if sign not in SIGNS:
        return jsonify(ok=False, message="Unknown sign"), 400
    return jsonify(ok=camera.start_recording(sign))


@app.post("/api/delete_last")
def api_delete_last():
    sign = request.json.get("sign", "").upper()
    return jsonify(ok=model.delete_last_take(sign))


@app.post("/api/upload")
def api_upload():
    from importer import import_files
    sign = request.form.get("sign", "").upper()
    if sign not in SIGNS:
        return jsonify(ok=False, message="Pick a sign first"), 400
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in request.files.getlist("videos"):
            p = Path(tmp) / Path(f.filename).name
            f.save(p)
            paths.append(p)
        saved, failed = import_files(sign, paths)
    msg = f"Saved {saved} take(s) of {sign}."
    if failed:
        msg += f" Hands not visible in: {', '.join(failed)}."
    return jsonify(ok=True, message=msg)


@app.post("/api/train")
def api_train():
    if training["running"]:
        return jsonify(ok=False, message="Already training")

    def job():
        training["running"] = True
        try:
            training["result"] = model.train()
            recognizer.reload()
        except Exception as err:
            training["result"] = {"ok": False, "message": str(err)}
        training["running"] = False

    threading.Thread(target=job, daemon=True).start()
    return jsonify(ok=True)


# ---------------------------------------------------------------- text / speech to sign

@app.post("/api/to_sign")
def api_to_sign():
    text = request.json.get("text", "")
    items = []
    for word in to_isl_order(text):
        if model.has_clip(word):
            items.append({"word": word, "spelled": False, "clips": [word]})
        else:  # finger-spell it with the letter / number clips you recorded
            letters = [c for c in word if c.isalnum()]
            items.append({"word": word, "spelled": True, "clips": letters})
    return jsonify(text=text, items=items)


@app.post("/api/listen")
def api_listen():
    try:
        return jsonify(ok=True, text=speech.listen(seconds=float(request.json.get("seconds", 5))))
    except Exception as err:
        return jsonify(ok=False, message=f"Microphone or speech model problem: {err}")


@app.post("/api/transcribe")
def api_transcribe():
    f = request.files.get("audio")
    if not f:
        return jsonify(ok=False, message="No file"), 400
    try:
        return jsonify(ok=True, text=speech.transcribe_wav(f.read()))
    except Exception as err:
        return jsonify(ok=False, message=f"Could not read that audio: {err}")


# ---------------------------------------------------------------- quiz

@app.route("/api/quiz/next")
def api_quiz_next():
    labels = recognizer.labels
    if not labels:
        return jsonify(ok=False, message="Train the recogniser first (Record signs page).")
    return jsonify(ok=True, sign=random.choice(labels))


if __name__ == "__main__":
    camera.start()
    print("\nSignConnect is running: open http://127.0.0.1:5000 in your browser\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
