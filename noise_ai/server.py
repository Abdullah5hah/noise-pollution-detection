"""Web server for the live dashboard.

Run with: python -m noise_ai.server          this computer only
          python -m noise_ai.server --lan    also phones on the same network
"""

import argparse
import csv
import io
import json
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager
from itertools import groupby
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi import Path as PathParameter
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from noise_ai import config
from noise_ai.cnn import SoundCNN, load_model
from noise_ai.levels import a_weighted_dbfs, equivalent_level, noise_band
from noise_ai.monitor import Classification, LiveAnalyser, Reading, classify
from noise_ai.preprocessing import condition
from noise_ai.storage import Storage

DEVICE_ID_PATTERN = r"^[0-9a-zA-Z-]{8,64}$"

DeviceInPath = Annotated[str, PathParameter(pattern=DEVICE_ID_PATTERN)]
Minutes = Annotated[int, Query(ge=1, le=config.MAX_HISTORY_MINUTES)]


class StreamStart(BaseModel):
    """First WebSocket message; binary float32 little-endian mono audio follows."""

    device_id: str = Field(pattern=DEVICE_ID_PATTERN)
    sample_rate: int = Field(
        ge=config.MIN_INPUT_SAMPLE_RATE, le=config.MAX_INPUT_SAMPLE_RATE
    )


class ReferenceReading(BaseModel):
    reference_dba: float = Field(
        ge=config.REFERENCE_DBA_RANGE[0], le=config.REFERENCE_DBA_RANGE[1]
    )


def _classification_json(result: Classification | None) -> dict | None:
    if result is None:
        return None
    return {
        "label": result.label,
        "confidence": result.confidence,
        "top": [{"label": name, "probability": p} for name, p in result.top],
    }


def _level_json(dbfs_a: float, offset: float | None) -> dict:
    dba = None if offset is None else dbfs_a + offset
    return {
        "dbfs_a": dbfs_a,
        "dba": dba,
        "band": None if dba is None else noise_band(dba),
    }


def _chart_points(rows: list, levels: list[float], minutes: int) -> tuple[list, float]:
    """Average readings into equal time bins; returns (points, seconds per bin)."""
    width = max(
        config.ANALYSIS_INTERVAL_SECONDS, 60 * minutes / config.MAX_CHART_POINTS
    )
    points = []
    pairs = zip(rows, levels)
    for _, group in groupby(pairs, key=lambda pair: int(pair[0]["time"] / width)):
        members = list(group)
        labels = Counter(row["label"] for row, _ in members)
        points.append(
            {
                "time": members[0][0]["time"],
                "level": equivalent_level(level for _, level in members),
                "label": labels.most_common(1)[0][0],
            }
        )
    return points, width


def _cross_validation_scores() -> dict | None:
    path = config.RESULTS_DIR / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["cnn"]["mean"]


def _same_origin(websocket: WebSocket) -> bool:
    """Browsers do not apply CORS to WebSockets, so other sites are refused here."""
    origin = websocket.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == websocket.headers.get("host")


def create_app(
    model_path: Path = config.CNN_FILE, database_path: Path = config.DATABASE_FILE
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = load_model(model_path)
        app.state.storage = Storage(database_path)
        yield
        app.state.storage.close()

    app = FastAPI(title="Noise monitor", lifespan=lifespan)

    def get_storage(request: Request) -> Storage:
        return request.app.state.storage

    def get_model(request: Request) -> SoundCNN:
        return request.app.state.model

    StorageDependency = Annotated[Storage, Depends(get_storage)]
    ModelDependency = Annotated[SoundCNN, Depends(get_model)]

    @app.get("/api/info")
    def info() -> dict:
        return {
            "classes": config.CLASS_NAMES,
            "min_confidence": config.MIN_CONFIDENCE,
            "limit_dba": config.NOISE_LIMIT_DBA,
            "bands": [
                {"name": name, "below": below} for name, below in config.NOISE_BANDS
            ],
            "calibration_seconds": config.CALIBRATION_SECONDS,
            "cross_validation": _cross_validation_scores(),
        }

    @app.get("/api/devices/{device_id}/history")
    def history(
        device_id: DeviceInPath, storage: StorageDependency, minutes: Minutes = 5
    ) -> dict:
        rows = storage.readings(device_id, time.time() - 60 * minutes)
        offset, n_references = storage.calibration(device_id)
        levels = [row["dbfs_a"] + (offset or 0.0) for row in rows]
        points, point_seconds = _chart_points(rows, levels, minutes)
        return {
            "calibration": {"offset_db": offset, "references": n_references},
            "points": points,
            "point_seconds": point_seconds,
            "summary": {
                "seconds": len(rows),
                "leq": equivalent_level(levels) if levels else None,
                "max": max(levels, default=None),
                "seconds_over_limit": None
                if offset is None
                else sum(level > config.NOISE_LIMIT_DBA for level in levels),
                "sounds": Counter(
                    row["label"] or "uncertain"
                    for row in rows
                    if row["confidence"] is not None
                ),
            },
        }

    @app.get("/api/devices/{device_id}/export.csv")
    def export(
        device_id: DeviceInPath, storage: StorageDependency, minutes: Minutes = 60
    ) -> Response:
        offset, _ = storage.calibration(device_id)
        text = io.StringIO()
        writer = csv.writer(text)
        writer.writerow(["unix_time", "dbfs_a", "dba", "sound", "confidence"])
        for row in storage.readings(device_id, time.time() - 60 * minutes):
            dba = None if offset is None else round(row["dbfs_a"] + offset, 2)
            writer.writerow(
                [row["time"], row["dbfs_a"], dba, row["label"], row["confidence"]]
            )
        return Response(
            text.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=noise_history.csv"},
        )

    @app.post("/api/devices/{device_id}/calibration")
    def calibrate(
        device_id: DeviceInPath, body: ReferenceReading, storage: StorageDependency
    ) -> dict:
        """Compare a sound level meter with the last seconds of this device."""
        recent = storage.readings(
            device_id, time.time() - config.CALIBRATION_MAX_AGE_SECONDS
        )[-config.CALIBRATION_SECONDS :]
        if len(recent) < config.CALIBRATION_SECONDS:
            raise HTTPException(
                409,
                f"Monitor for at least {config.CALIBRATION_SECONDS} seconds first.",
            )
        measured = equivalent_level(row["dbfs_a"] for row in recent)
        storage.add_calibration(device_id, body.reference_dba - measured)
        offset, n_references = storage.calibration(device_id)
        return {"offset_db": offset, "references": n_references}

    @app.delete("/api/devices/{device_id}/calibration", status_code=204)
    def reset_calibration(
        device_id: DeviceInPath, storage: StorageDependency
    ) -> None:
        storage.clear_calibration(device_id)

    @app.post("/api/classify")
    def classify_file(file: UploadFile, model: ModelDependency) -> dict:
        """Classify the centre 4 seconds of an audio file."""
        data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
        if len(data) > config.MAX_UPLOAD_BYTES:
            limit = config.MAX_UPLOAD_BYTES // 1024**2
            raise HTTPException(413, f"The file is larger than {limit} MB.")
        try:
            samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            result = classify(model, samples, rate)
            level = a_weighted_dbfs(condition(samples, rate))
        except (sf.SoundFileError, ValueError) as error:
            raise HTTPException(
                400, "This file could not be read. Try a WAV, MP3, FLAC or OGG file."
            ) from error
        return {"dbfs_a": level, **_classification_json(result)}

    @app.websocket("/ws/monitor")
    async def monitor(websocket: WebSocket) -> None:
        if not _same_origin(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        storage: Storage = websocket.app.state.storage
        try:
            start = StreamStart.model_validate_json(await websocket.receive_text())
            analyser = LiveAnalyser(websocket.app.state.model, start.sample_rate)
            while True:
                samples = np.frombuffer(await websocket.receive_bytes(), dtype="<f4")
                for reading in await run_in_threadpool(analyser.add, samples):
                    message = await run_in_threadpool(
                        _store, storage, start.device_id, reading
                    )
                    await websocket.send_json(message)
        except WebSocketDisconnect:
            pass
        except (ValidationError, ValueError, KeyError):  # malformed client data
            await websocket.close(code=1003)

    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True))
    return app


def _store(storage: Storage, device_id: str, reading: Reading) -> dict:
    now = time.time()
    result = reading.classification
    storage.add_reading(
        now,
        device_id,
        reading.dbfs_a,
        result.label if result else None,
        result.confidence if result else None,
    )
    offset, _ = storage.calibration(device_id)
    return {
        "time": now,
        **_level_json(reading.dbfs_a, offset),
        "classification": _classification_json(result),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--lan",
        action="store_true",
        help="accept phones on your network, over HTTPS with a self-signed certificate",
    )
    args = parser.parse_args()
    if not config.CNN_FILE.is_file():
        print(
            f"Error: {config.CNN_FILE} not found. Run: python -m noise_ai.train",
            file=sys.stderr,
        )
        return 1
    options = {"host": "127.0.0.1"}
    address = f"http://localhost:{args.port}"
    if args.lan:
        from noise_ai.certificate import create_certificate, lan_address

        ip = lan_address()
        certificate, key = create_certificate(ip, config.DATA_DIR / "certificate")
        options = {"host": "0.0.0.0", "ssl_certfile": certificate, "ssl_keyfile": key}
        address = f"https://{ip}:{args.port}"
    print(f"Open {address} in a browser. Press Ctrl+C to stop.", flush=True)
    uvicorn.run(create_app(), port=args.port, log_level="warning", **options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
