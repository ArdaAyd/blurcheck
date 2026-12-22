"""The web app, end to end."""
import io
import os

import cv2
import numpy as np
import pytest

from app.server import app
from blurcheck.predict import ROOT


@pytest.fixture
def client():
    return app.test_client()


def send(client, data, name="photo.jpg", **fields):
    return client.post("/api/check", data={"photo": (io.BytesIO(data), name), **fields}, content_type="multipart/form-data")


def png(array):
    return cv2.imencode(".png", array)[1].tobytes()


def test_page_opens(client):
    page = client.get("/")
    assert page.status_code == 200 and "Is your photo" in page.get_data(as_text=True)


@pytest.mark.parametrize("label", ["sharp", "defocus", "motion"])
def test_examples(client, label):
    with open(os.path.join(ROOT, "app", "static", "examples", f"{label}.jpg"), "rb") as f:
        r = send(client, f.read()).get_json()
    assert r["label"] == label
    assert sum(r["probabilities"].values()) == pytest.approx(1)
    assert r["reasons"]


def test_still_camera_rules_out_shake(client):
    """The live camera sends still=1 when two frames show that nothing moved."""
    with open(os.path.join(ROOT, "app", "static", "examples", "motion.jpg"), "rb") as f:
        r = send(client, f.read(), still="1").get_json()
    assert r["closest"] != "motion" and r["probabilities"]["motion"] == 0
    assert sum(r["probabilities"].values()) == pytest.approx(1)
    assert "not shake" in r["reasons"][-1]


def test_bad_requests(client):
    assert client.post("/api/check").status_code == 400
    assert send(client, b"hello", "note.txt").status_code == 415
    assert send(client, bytes(26 * 1024 * 1024)).status_code == 413
    assert send(client, png(np.zeros((400, 400, 3), np.uint8))).get_json()["label"] == "unsure"
    assert send(client, png(np.zeros((80, 80, 3), np.uint8))).get_json()["label"] == "unsure"
