import io

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from noise_ai.cnn import SoundCNN, save_model
from noise_ai.server import create_app

DEVICE = "device-0001"
URL = f"/api/devices/{DEVICE}"
RATE = 16_000


@pytest.fixture
def client(tmp_path):
    torch.manual_seed(0)
    save_model(SoundCNN(), tmp_path / "cnn.pt")  # untrained: only checks plumbing
    app = create_app(tmp_path / "cnn.pt", tmp_path / "monitor.sqlite3")
    with TestClient(app) as test_client:
        yield test_client


def tone(seconds, amplitude=0.5):
    time = np.arange(int(RATE * seconds)) / RATE
    return (amplitude * np.sin(2 * np.pi * 1000 * time)).astype("<f4")


def stream(client, seconds):
    with client.websocket_connect("/ws/monitor") as socket:
        socket.send_json({"device_id": DEVICE, "sample_rate": RATE})
        socket.send_bytes(tone(seconds).tobytes())
        return [socket.receive_json() for _ in range(seconds)]


def test_live_stream_is_analysed_and_stored(client):
    messages = stream(client, 5)
    assert messages[0]["classification"] is None
    assert len(messages[4]["classification"]["top"]) == 3
    assert messages[4]["dbfs_a"] == pytest.approx(-9.03, abs=0.1)
    assert messages[4]["dba"] is None and messages[4]["band"] is None

    data = client.get(f"{URL}/history").json()
    assert data["summary"]["seconds"] == 5
    assert data["summary"]["leq"] == pytest.approx(-9.03, abs=0.1)
    assert data["summary"]["seconds_over_limit"] is None
    assert sum(data["summary"]["sounds"].values()) == 2
    assert len(client.get(f"{URL}/export.csv").text.splitlines()) == 6
    assert client.get("/api/devices/another-device/history").json()["points"] == []


def test_calibration_converts_levels_to_dba(client):
    assert client.post(f"{URL}/calibration", json={"reference_dba": 80}).status_code == 409
    stream(client, 5)
    for reference in (79, 81):
        response = client.post(f"{URL}/calibration", json={"reference_dba": reference})
        assert response.status_code == 200
    assert response.json()["references"] == 2
    assert response.json()["offset_db"] == pytest.approx(89.03, abs=0.1)

    summary = client.get(f"{URL}/history").json()["summary"]
    assert summary["leq"] == pytest.approx(80, abs=0.1)
    assert summary["seconds_over_limit"] == 5
    live = stream(client, 1)[0]
    assert live["dba"] == pytest.approx(80, abs=0.1)
    assert live["band"] == "Loud"

    assert client.delete(f"{URL}/calibration").status_code == 204
    assert client.get(f"{URL}/history").json()["calibration"]["offset_db"] is None


@pytest.mark.parametrize("reference", [-5, 500, "loud", None])
def test_impossible_reference_readings_are_rejected(client, reference):
    response = client.post(f"{URL}/calibration", json={"reference_dba": reference})
    assert response.status_code == 422


def test_long_histories_are_averaged_into_fewer_points(client):
    stream(client, 5)
    data = client.get(f"{URL}/history?minutes=1440").json()
    assert data["point_seconds"] == 120
    assert len(data["points"]) <= 2
    assert data["summary"]["seconds"] == 5


def test_file_classification(client):
    buffer = io.BytesIO()
    sf.write(buffer, tone(2), RATE, format="WAV")
    response = client.post("/api/classify", files={"file": buffer.getvalue()})
    assert response.status_code == 200
    assert len(response.json()["top"]) == 3
    response = client.post("/api/classify", files={"file": b"not audio"})
    assert response.status_code == 400


@pytest.mark.parametrize(
    "start",
    [
        {"device_id": DEVICE, "sample_rate": 1},
        {"device_id": "../x", "sample_rate": RATE},
        {},
    ],
)
def test_bad_stream_start_is_refused(client, start):
    with client.websocket_connect("/ws/monitor") as socket:
        socket.send_json(start)
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()


def test_invalid_samples_close_the_stream(client):
    with client.websocket_connect("/ws/monitor") as socket:
        socket.send_json({"device_id": DEVICE, "sample_rate": RATE})
        socket.send_bytes(np.full(RATE, np.nan, "<f4").tobytes())
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()


def test_other_websites_cannot_open_the_stream(client):
    headers = {"origin": "https://example.com"}
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/monitor", headers=headers):
            pass


def test_dashboard_is_served(client):
    assert "Noise monitor" in client.get("/").text
    for name in ("app.js", "chart.js", "icons.js", "recorder.js", "spectrum.js", "style.css"):
        assert client.get(f"/{name}").status_code == 200
