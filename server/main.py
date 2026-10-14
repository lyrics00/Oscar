"""
HTTP API around the detection pipelines, for deploying to Google Cloud Run.

Run locally: python3 server/main.py (or, from the project root: uvicorn server.main:app --port 8080)
POST an image (multipart field "file", header X-API-Key matching $API_KEY) to /detect/salient or /detect/integrated.
Add ?include_images=true to get the debug images back as base64 PNGs.
"""

import base64
import hmac
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from starlette.concurrency import run_in_threadpool
from fastapi import Depends, FastAPI, File, HTTPException, Query, Security, UploadFile
from fastapi.security import APIKeyHeader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets this file run directly

from pipelines import integrated_detection, salient_pipeline
from segmentation import salient

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

# Models are loaded once at startup and reused. They aren't thread-safe, and
# FastAPI runs sync endpoints in a threadpool, so one request runs at a time.
_models = {}
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    _models["salient"] = salient.load_session()
    _models["integrated"] = integrated_detection.load_models()
    yield
    _models.clear()


app = FastAPI(title="Oscar detection API", lifespan=lifespan)

# Set API_KEY in the environment (on Cloud Run: from Secret Manager). Clients send it as X-API-Key.
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str = Security(_api_key_header)):
    expected = os.environ.get("API_KEY")
    if not expected:
        raise HTTPException(503, "server has no API_KEY configured")
    if not key or not hmac.compare_digest(key, expected):
        raise HTTPException(401, "invalid API key")


def decode_image(data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "file is not a readable image")
    return image


def run(pipeline_module, name, data, include_images):
    image = decode_image(data)
    with _lock:
        images, meta = pipeline_module.process(image, _models[name])
    result = {"meta": meta}
    if include_images:
        result["images"] = {
            key: base64.b64encode(cv2.imencode(".png", img)[1]).decode()
            for key, img in images.items()
        }
    return result


async def read_upload(file: UploadFile):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image too large")
    return data


@app.get("/healthz")
def healthz():
    return {"status": "ok", "models": sorted(_models)}


@app.post("/detect/salient", dependencies=[Depends(require_api_key)])
async def detect_salient(file: UploadFile = File(...), include_images: bool = Query(False)):
    data = await read_upload(file)
    return await run_in_pool(salient_pipeline, "salient", data, include_images)


@app.post("/detect/integrated", dependencies=[Depends(require_api_key)])
async def detect_integrated(file: UploadFile = File(...), include_images: bool = Query(False)):
    data = await read_upload(file)
    return await run_in_pool(integrated_detection, "integrated", data, include_images)


async def run_in_pool(pipeline_module, name, data, include_images):
    return await run_in_threadpool(run, pipeline_module, name, data, include_images)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8080)))
