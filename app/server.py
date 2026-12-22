"""BlurCheck web app.

Run from the project folder:  python -m app.server
"""
import json
import os

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from blurcheck.predict import ROOT, BlurChecker

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.json.ensure_ascii = False
checker = BlurChecker()
with open(os.path.join(ROOT, "model", "results.json"), encoding="utf-8") as f:
    RESULTS = json.load(f)


@app.get("/")
def home():
    accuracy = RESULTS["models"][RESULTS["chosen"]]["test"]
    photos = 3 * (RESULTS["train_scenes"] + RESULTS["test_scenes"])
    return render_template("index.html", accuracy=f"{accuracy * 100:.0f}", test_photos=RESULTS["test_photos"], photos=f"{photos:,}")


@app.post("/api/check")
def check():
    upload = request.files.get("photo")
    if upload is None or not upload.filename:
        return jsonify(error="No photo arrived. Pick a file and try again."), 400
    image = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)   # never written to disk
    if image is None:
        return jsonify(error="We couldn't open that file. Try a JPG or PNG."), 415
    return jsonify(checker.check(image, still=request.form.get("still") == "1"))


@app.get("/health")
def health():
    return "ok"


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error="That photo is too large. The limit is 25 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)))
