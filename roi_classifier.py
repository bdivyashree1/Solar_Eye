import os, json
import numpy as np
import cv2
from tensorflow.keras.models import load_model

DEFAULT_MODEL_PATH = "models/mobilenetV2_best.keras"
DEFAULT_LABELMAP = "models/labelmap.json"

def load_severity_model(path=DEFAULT_MODEL_PATH, labelmap_path=DEFAULT_LABELMAP):
    """
    Returns (clf, labelmap_list_or_None)
    labelmap expected as {"0":"bird_mild","1":"bird_severe",...}
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Severity model not found: {path}")
    clf = load_model(path)

    labelmap = None
    if labelmap_path and os.path.exists(labelmap_path):
        with open(labelmap_path, "r") as f:
            raw = json.load(f)
            # ensure list ordered by numeric key if possible
            try:
                labelmap = [raw[str(i)] for i in range(len(raw))]
            except Exception:
                items = sorted(raw.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else x[0])
                labelmap = [v for k, v in items]
    return clf, labelmap

def classify_roi(roi_image, clf, labelmap=None, img_size=(224,224)):
    """
    roi_image: numpy BGR crop
    clf: keras model
    labelmap: list mapping idx -> label (optional)
    returns: "mild" or "severe" or full label (like 'bird_severe') if mapping exists
    """
    if roi_image is None or roi_image.size == 0:
        return None

    img = cv2.resize(roi_image, img_size)
    img = img[..., ::-1]  # BGR->RGB
    img = img.astype("float32") / 255.0
    X = np.expand_dims(img, axis=0)

    pred = clf.predict(X, verbose=0)
    # handle common shapes
    if pred.ndim == 2 and pred.shape[1] == 1:
        val = float(pred[0][0])
        return "severe" if val > 0.5 else "mild"

    if pred.ndim == 2 and pred.shape[1] == 2:
        idx = int(np.argmax(pred[0]))
        if labelmap:
            lbl = labelmap[idx].lower()
            if "severe" in lbl: return lbl
            if "mild" in lbl: return lbl
        return "severe" if idx == 1 else "mild"

    # multi-class
    if labelmap:
        idx = int(np.argmax(pred[0]))
        lbl = labelmap[idx].lower()
        # if labelmap entries like 'bird_severe' -> return that full label
        if "severe" in lbl or "mild" in lbl:
            return lbl
        # try to map by keywords
        if "severe" in lbl:
            return "severe"
        if "mild" in lbl:
            return "mild"

    # fallback: highest-prob class index -> decide mild/severe by name if possible
    idx = int(np.argmax(pred[0]))
    try:
        lbl = labelmap[idx].lower() if labelmap else ""
        if "severe" in lbl: return lbl
        if "mild" in lbl: return lbl
    except Exception:
        pass

    return "mild"
