"""
Raspberry Pi client: grab a camera frame, send it to the cloud API, print the
measurements, and save the annotated result image.

Setup on the Pi: `pip install -r requirements.txt` (in this folder) and, for the Pi Camera
Module, `sudo apt install python3-picamera2` (use a venv made with --system-site-packages).

  OSCAR_API_URL=https://oscar-api-xxxxx.run.app
  OSCAR_API_KEY=...

Put those two lines in a .env file in the folder you run this from (or export them).
  python pi_client.py --pipeline salient
"""

import argparse
import base64
import os
import time

import cv2
import requests
from dotenv import load_dotenv

CAMERA_INDEX = 0
FRAME_SIZE = (1920, 1080)  # Pi Camera Module frame size

load_dotenv()  # reads .env from the current directory, if there is one


def capture_picamera(warmup_s=2):
    """Grab a frame from a Pi Camera Module. OpenCV can't read these; picamera2 can."""
    from picamera2 import Picamera2

    camera = Picamera2()
    # picamera2's "RGB888" is laid out blue-green-red in memory, which is what OpenCV expects
    camera.configure(camera.create_still_configuration(main={"size": FRAME_SIZE, "format": "RGB888"}))
    camera.start()
    time.sleep(warmup_s)  # let auto-exposure settle
    image = camera.capture_array()
    camera.stop()
    camera.close()
    return image


def capture_image(camera_index=CAMERA_INDEX, warmup_frames=30, timeout_s=5):
    """Grab a frame: from a Pi Camera Module if there is one, else from a USB camera via OpenCV."""
    try:
        return capture_picamera()
    except Exception as e:  # picamera2 not installed, or no Pi Camera Module attached
        print(f"No Pi camera ({type(e).__name__}); trying OpenCV camera {camera_index}")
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
