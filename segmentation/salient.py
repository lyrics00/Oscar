"""
Class-agnostic main-object segmentation with a salient-object model (rembg's
isnet-general-use, ~0.8s per frame on CPU). It finds the foreground object
without comparing colors to the backdrop, so clear plastic works too.

Setup: `pip install "rembg[cpu]"`; the model (~180MB) downloads on first run.
"""

import cv2
import numpy as np
from rembg import new_session, remove

MODEL = "isnet-general-use"


def load_session():
    return new_session(MODEL)


def salient_mask(image, session, min_area_frac=0.005):
    """
    Mask (255 = object) of the largest foreground blob, with holes filled. All
    zeros if there is no blob over min_area_frac of the frame.
    """
    alpha = remove(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), session=session, only_mask=True)
    binary = (np.asarray(alpha) > 127).astype(np.uint8) * 255

    mask = np.zeros(binary.shape, dtype=np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) >= min_area_frac * binary.size:
            cv2.drawContours(mask, [biggest], -1, 255, thickness=cv2.FILLED)
    return mask
