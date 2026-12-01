"""Hugging Face model loading and vehicle inference (bus / car / van)."""

from __future__ import annotations

import os
from collections import Counter
from functools import lru_cache

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.results import Results

DEFAULT_MODEL_REPO = "YOUR_HF_USERNAME/vehicle-detection-yolo"
DEFAULT_MODEL_FILE = "vehicle_yolo_best.pt"
DEFAULT_IMGSZ = int(os.getenv("MODEL_IMGSZ", "640"))
CLASS_NAMES = ("bus", "car", "van")


@lru_cache(maxsize=2)
def load_model(
    repo_id: str = DEFAULT_MODEL_REPO,
    filename: str = DEFAULT_MODEL_FILE,
    token: str | None = None,
) -> YOLO:
    """Download the weights from Hugging Face (cached) and return a YOLO model."""
    weights = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
    return YOLO(weights)


def detect(
    image: Image.Image | np.ndarray,
    model: YOLO,
    conf: float = 0.40,
    iou: float = 0.50,
    imgsz: int = DEFAULT_IMGSZ,
) -> tuple[dict[str, int], np.ndarray, Results]:
    """Run inference and return class counts, an RGB annotated image, and raw results."""
    result = model.predict(
        source=image, imgsz=imgsz, conf=conf, iou=iou, verbose=False
    )[0]
    found = Counter(model.names[int(c)] for c in result.boxes.cls.tolist())
    counts = {name: int(found.get(name, 0)) for name in CLASS_NAMES}
    annotated = np.ascontiguousarray(result.plot()[..., ::-1])
    return counts, annotated, result
