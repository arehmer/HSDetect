"""
PatchPoseClassifier: lying / not lying per person box from a patch of the raw
frame, classified by an ONNX model (trained by HSDetectTrain/PoseClassifier,
which writes the parameter file pose_engine_params.json next to the model).

Patch of a box: the square window of side max(patch, longer box side) with
the box centred, moved into the frame, scaled down to patch x patch by area
averaging. Boxes with a side above max_box_side are not classified.

Results are added as columns, as by BoxPoseClassifier:
    pose_score : P(lying) - threshold, >= 0 means lying
    pose_label : 1 = lying, 0 = not lying, -1 = box not classified

In an InferenceEngine its inputs are the boxes (YOLO_EnDecode_Engine or
BgBoxFilter) and the raw input frame. classify() takes a frame and boxes
directly.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from hsdetect import Engine

IS_ENGINE_MODULE = True


def build_patch_classifier_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'PatchPoseClassifier':
        return PatchPoseClassifier(**kwargs)
    raise TypeError(f'Unknown patch classifier {name}!')


def area_weights(size: int, out: int) -> np.ndarray:
    """(out, size) matrix: output pixel i is the mean of the input pixels
    under [i, i + 1) * size / out, partly covered ones weighted by their share."""
    edges = np.arange(out + 1) * size / out
    j = np.arange(size)[None, :]
    overlap = np.minimum(edges[1:, None], j + 1) - np.maximum(edges[:-1, None], j)
    return np.clip(overlap, 0, None) * out / size


def area_resize(window: np.ndarray, out: int) -> np.ndarray:
    """Square window scaled down to out x out float32 by area averaging (the
    same code as in the training, HSDetectTrain/PoseClassifier/dataset.py)."""
    window = window.astype(np.float64)
    if window.shape[0] != out:
        w = area_weights(window.shape[0], out)
        window = w @ window @ w.T
    return window.astype(np.float32)


class PatchPoseClassifier(Engine):

    name = 'PatchPoseClassifier'

    def __init__(self, model_file, patch, max_box_side, threshold,
                 positive_label, SensorType=None):
        self.SensorType = SensorType
        self.patch = patch
        self.max_box_side = max_box_side
        self.threshold = threshold
        self.positive_label = positive_label
        self.model_file = model_file

    @property
    def model_file(self):
        return self._model_file

    @model_file.setter
    def model_file(self, model_file):
        import onnxruntime as ort
        self._session = ort.InferenceSession(str(model_file),
                                             providers=['CPUExecutionProvider'])
        self._input_name = self._session.get_inputs()[0].name
        self._model_file = Path(model_file).as_posix()

    @property
    def patch(self):
        return self._patch

    @patch.setter
    def patch(self, patch):
        self._patch = int(patch)

    @property
    def max_box_side(self):
        return self._max_box_side

    @max_box_side.setter
    def max_box_side(self, max_box_side):
        self._max_box_side = int(max_box_side)

    @property
    def threshold(self):
        return self._threshold

    @threshold.setter
    def threshold(self, threshold):
        self._threshold = float(threshold)

    def window(self, box, h: int, w: int):
        """Window (x, y, side) in the h x w frame for the box (xtl, ytl, xbr,
        ybr), None if the box is not classified, see the module doc."""
        xtl, ytl, xbr, ybr = box
        if not np.all(np.isfinite(box)):
            return None
        x0, y0 = max(int(np.floor(xtl)), 0), max(int(np.floor(ytl)), 0)
        x1, y1 = min(int(np.ceil(xbr)), w), min(int(np.ceil(ybr)), h)
        bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0 or max(bw, bh) > self.max_box_side:
            return None
        s = min(max(self.patch, bw, bh), h, w)
        wx = min(max(x0 - (s - bw) // 2, 0), w - s)
        wy = min(max(y0 - (s - bh) // 2, 0), h - s)
        return wx, wy, s

    def patches(self, frame: np.ndarray, boxes: pd.DataFrame):
        """(n, patch, patch, 1) float32 patches of the classified boxes and a
        boolean mask (len(boxes),) of them."""
        h, w = frame.shape[:2]
        if h < self.patch or w < self.patch:
            raise ValueError(f'Frame {frame.shape} is smaller than the patch {self.patch}.')
        coords = boxes[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.float64)
        valid = np.zeros(len(boxes), bool)
        out = []
        for k, box in enumerate(coords):
            win = self.window(box, h, w)
            if win is None:
                continue
            wx, wy, s = win
            out.append(area_resize(frame[wy:wy + s, wx:wx + s], self.patch))
            valid[k] = True
        X = (np.stack(out)[..., None] if out
             else np.zeros((0, self.patch, self.patch, 1), np.float32))
        return X, valid

    def probabilities(self, frame: np.ndarray, boxes: pd.DataFrame):
        """P(lying) per box (NaN if not classified) and the mask of the classified ones."""
        X, valid = self.patches(frame, boxes)
        prob = np.full(len(boxes), np.nan)
        if len(X):
            prob[valid] = self._session.run(None, {self._input_name: X})[0].ravel()
        return prob, valid

    def classify(self, frame: np.ndarray, boxes: pd.DataFrame) -> pd.DataFrame:
        """Copy of boxes with pose_score and pose_label (see module doc)."""
        boxes = boxes.copy()
        prob, valid = self.probabilities(frame, boxes)
        boxes['pose_score'] = prob - self.threshold
        boxes['pose_label'] = np.where(valid, (prob >= self.threshold).astype(int), -1)
        return boxes

    def __call__(self, boxes: pd.DataFrame, frame: dict):
        if boxes is None:
            return None
        return self.classify(frame['frame'], boxes)

    def save(self):
        return {'name': self.name,
                'model_file': self.model_file,
                'patch': self.patch,
                'max_box_side': self.max_box_side,
                'threshold': self.threshold,
                'positive_label': self.positive_label}
