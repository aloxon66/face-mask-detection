"""Shared face-mask detection logic for the Gradio and Streamlit demos."""
import os

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROTOTXT = os.path.join(BASE_DIR, "face_detector", "deploy.prototxt")
WEIGHTS = os.path.join(BASE_DIR, "face_detector",
                       "res10_300x300_ssd_iter_140000.caffemodel")
MODEL_PATH = os.path.join(BASE_DIR, "mask_detector.h5")


class PatchedDense(Dense):
    # models saved with newer Keras include a `quantization_config` key
    # that older Keras versions do not recognise
    def __init__(self, *args, quantization_config=None, **kwargs):
        super().__init__(*args, **kwargs)


_face_net = None
_mask_net = None


def _load():
    global _face_net, _mask_net
    if _face_net is None:
        _face_net = cv2.dnn.readNet(PROTOTXT, WEIGHTS)
        _mask_net = load_model(MODEL_PATH,
                               custom_objects={"Dense": PatchedDense},
                               compile=False)
    return _face_net, _mask_net


def annotate(rgb_image, min_confidence=0.5):
    """Take an RGB numpy image, return (annotated RGB image, list of results)."""
    face_net, mask_net = _load()

    frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    # collect candidate boxes, then drop overlapping duplicates (NMS)
    cand, scores = [], []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < min_confidence:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")
        (x1, y1) = (max(0, x1), max(0, y1))
        (x2, y2) = (min(w - 1, x2), min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cand.append((int(x1), int(y1), int(x2), int(y2)))
        scores.append(conf)

    keep = []
    if cand:
        xywh = [[x1, y1, x2 - x1, y2 - y1] for (x1, y1, x2, y2) in cand]
        keep = np.array(cv2.dnn.NMSBoxes(xywh, scores, min_confidence, 0.4)
                        ).flatten().tolist()

    faces, boxes = [], []
    for k in keep:
        (x1, y1, x2, y2) = cand[k]
        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224)).astype("float32")
        faces.append(preprocess_input(face))
        boxes.append((x1, y1, x2, y2))

    results = []
    if faces:
        preds = mask_net.predict(np.array(faces, dtype="float32"),
                                 batch_size=32, verbose=0)
        for (x1, y1, x2, y2), (mask, no_mask) in zip(boxes, preds):
            label = "Mask" if mask > no_mask else "No Mask"
            conf = float(max(mask, no_mask)) * 100
            color = (0, 200, 0) if label == "Mask" else (220, 0, 0)  # RGB
            text = f"{label}: {conf:.1f}%"

            scale = max(0.6, w / 700)
            thick = max(2, w // 400)
            cv2.rectangle(rgb_image, (x1, y1), (x2, y2), color, thick)
            cv2.putText(rgb_image, text, (x1, max(y1 - 10, int(30 * scale))),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
            results.append(text)

    return rgb_image, results
