"""
Raspberry Pi client: grab a camera frame, send it to the cloud API, print the
measurements, and save the annotated result image.

Needs only `pip install opencv-python-headless requests` on the Pi.

  export OSCAR_API_URL=https://oscar-api-xxxxx.run.app
  export OSCAR_API_KEY=...
  python pi_client.py --pipeline salient
"""

import argparse
import base64
import os
import time

import cv2
import requests

CAMERA_INDEX = 0


def capture_image(camera_index=CAMERA_INDEX, warmup_frames=30, timeout_s=5):
    """Grab a frame once the camera has warmed up (first reads are often dark or fail)."""
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}.")
    image, good = None, 0
    deadline = time.time() + timeout_s
    while good < warmup_frames and time.time() < deadline:
        ok, frame = camera.read()
        if ok:
            image, good = frame, good + 1
        else:
            time.sleep(0.1)
    camera.release()
    if image is None:
        raise RuntimeError(f"Could not read a frame from camera {camera_index}.")
    return image


def detect(image, pipeline, api_url, api_key, include_images=True, timeout_s=120):
    """POST one frame to the API. Returns the response dict ({"meta": ..., "images": ...})."""
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode the frame.")
    response = requests.post(
        f"{api_url.rstrip('/')}/detect/{pipeline}",
        params={"include_images": str(include_images).lower()},
        files={"file": ("frame.jpg", jpg.tobytes(), "image/jpeg")},
        headers={"X-API-Key": api_key},
        timeout=timeout_s,
    )
    response.raise_for_status()
    return response.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["salient", "integrated"], default="salient")
    parser.add_argument("--out", default="result.png", help="where to save the annotated image")
    args = parser.parse_args()

    result = detect(capture_image(), args.pipeline, os.environ["OSCAR_API_URL"], os.environ["OSCAR_API_KEY"])

    objects = result["meta"]["objects"]
    print(f"{len(objects)} object(s) found")
    for obj in objects:
        print(obj)
    with open(args.out, "wb") as f:
        f.write(base64.b64decode(result["images"]["5_output.png"]))
    print(f"Saved annotated image to {args.out}")


if __name__ == "__main__":
    main()
