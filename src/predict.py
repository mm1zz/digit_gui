import numpy as np
from joblib import load

from features import hog_features


def load_payload(path: str):
    """
    返回 dict: {model, classes, dataset}
    """
    payload = load(path)
    if not isinstance(payload, dict) or "model" not in payload or "classes" not in payload:
        raise ValueError(f"Bad model file format: {path}")
    return payload


def predict_class_index(model, img28: np.ndarray) -> int:
    feat = hog_features(img28).reshape(1, -1)
    pred = model.predict(feat)[0]
    return int(pred)


def predict_char(payload: dict, img28: np.ndarray) -> str:
    idx = predict_class_index(payload["model"], img28)
    classes = payload["classes"]
    return str(classes[idx])