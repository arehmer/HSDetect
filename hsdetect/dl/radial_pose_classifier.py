"""
RadialPoseNet: lying / not lying per person box, classified by an ONNX model
(trained by HSDetectTrain/PoseClassification, which writes the parameter
file radial_pose_net_params.json next to the model) from two inputs:

    crop          (N, crop, crop, 1) float32: square window of the
                  background-subtracted frame at native resolution, centred
                  on the box centre C and rotated about it so that the
                  direction from the frame centre M to C points up. Sampled
                  bilinearly from the patch of the box, pixels outside it 0.
    box_features  (N, F) float32: box geometry, see box_features().

Patch of a box: the max_box_side x max_box_side window centred on the box
and moved into the frame, as cut in the training. Boxes with a side above
max_box_side are not classified.

Results are added as columns, as by PatchPoseClassifier:
    pose_score : P(lying) - threshold, >= 0 means lying
    pose_label : 1 = lying, 0 = not lying, -1 = box not classified

In an InferenceEngine its inputs are the boxes and the output of
BackgroundSub (frame - background).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from hsdetect import Engine

IS_ENGINE_MODULE = True

FEATURES = ('d', 'area', 'ratio', 'ratio_log', 'ratio_norm', 'ratio_normlog',
            'cos2phi', 'radial_align')


def build_radial_pose_classifier_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'RadialPoseNet':
        return RadialPoseNet(**kwargs)
    raise TypeError(f'Unknown radial pose classifier {name}!')


def box_features(boxes: pd.DataFrame, names: list, centre: tuple) -> np.ndarray:
    """
    (N, len(names)) box geometry, w = xbr - xtl, h = ybr - ytl, box centre
    (cx, cy), offset (dx, dy) from the frame centre:
        d              distance from the frame centre
        area           w * h
        ratio          w / h;  ratio_log: log(w / h)
        ratio_norm     long / short side;  ratio_normlog: its log
        cos2phi        (dx^2 - dy^2) / (dx^2 + dy^2), 0 at the centre
        radial_align   ratio_log * cos2phi
    """
    w = (boxes['xbr'] - boxes['xtl']).to_numpy(float)
    h = (boxes['ybr'] - boxes['ytl']).to_numpy(float)
    dx = (boxes['xtl'] + boxes['xbr']).to_numpy(float) / 2 - centre[0]
    dy = (boxes['ytl'] + boxes['ybr']).to_numpy(float) / 2 - centre[1]
    long_side, short_side = np.maximum(w, h), np.minimum(w, h)
    r2 = dx ** 2 + dy ** 2
    cos2phi = np.where(r2 > 0, (dx ** 2 - dy ** 2) / np.where(r2 > 0, r2, 1), 0.0)
    values = {'d': np.hypot(dx, dy), 'area': long_side * short_side,
              'ratio': w / h, 'ratio_log': np.log(w / h),
              'ratio_norm': long_side / short_side,
              'ratio_normlog': np.log(long_side / short_side),
              'cos2phi': cos2phi, 'radial_align': np.log(w / h) * cos2phi}
    return np.stack([values[n] for n in names], axis=1) if len(names) \
        else np.zeros((len(boxes), 0))


def sample_rotated(patches: np.ndarray, centres: np.ndarray, alpha: np.ndarray,
                   size: int) -> np.ndarray:
    """(N, size, size) float32 crops: crop pixel (i, j) = patch at
    centres + R(alpha) (u, v), u = j - (size - 1) / 2, v = i - (size - 1) / 2,
    bilinear, pixels outside the patch 0. Patch pixel (k, l) covers
    [l, l + 1) x [k, k + 1)."""
    n, h, w = patches.shape
    offsets = np.arange(size) - (size - 1) / 2
    u, v = offsets[None, None, :], offsets[None, :, None]
    cos, sin = np.cos(alpha)[:, None, None], np.sin(alpha)[:, None, None]
    fx = centres[:, 0, None, None] + u * cos - v * sin - 0.5
    fy = centres[:, 1, None, None] + u * sin + v * cos - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    wx, wy = fx - x0, fy - y0
    rows = np.arange(n)[:, None, None]
    out = np.zeros((n, size, size), np.float32)
    for dx, dy, weight in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)),
                           (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
        xi, yi = x0 + dx, y0 + dy
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        values = patches[rows, np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
        out += np.where(inside, weight * values, 0).astype(np.float32)
    return out


class RadialPoseNet(Engine):

    name = 'RadialPoseNet'

    def __init__(self, model_file, crop, frame_centre, box_features, max_box_side,
                 threshold, positive_label, rotate=True, input='bgsub',
                 preprocessing=None, SensorType=None):
        """input and preprocessing describe the frames of the training and
        are only kept: the frames come from the engine's input."""
        if input != 'bgsub':
            raise ValueError(f"RadialPoseNet needs background-subtracted frames, input {input!r}")
        unknown = set(box_features) - set(FEATURES)
        if unknown:
            raise ValueError(f'Unknown box features {sorted(unknown)}, known: {FEATURES}')
        self.SensorType = SensorType
        self.crop = int(crop)
        self.rotate = bool(rotate)
        self.frame_centre = tuple(float(c) for c in frame_centre)
        self.box_features = list(box_features)
        self.max_box_side = int(max_box_side)
        self.threshold = float(threshold)
        self.positive_label = positive_label
        self.input = input
        self.preprocessing = preprocessing
        self.model_file = model_file

    @property
    def model_file(self):
        return self._model_file

    @model_file.setter
    def model_file(self, model_file):
        import onnxruntime as ort
        self._session = ort.InferenceSession(str(model_file),
                                             providers=['CPUExecutionProvider'])
        names = [i.name for i in self._session.get_inputs()]
        expected = ['crop', 'box_features'] if self.box_features else ['crop']
        if sorted(names) != sorted(expected):
            raise ValueError(f'{model_file} has the inputs {names}, expected {expected}')
        self._model_file = Path(model_file).as_posix()

    def patches(self, frame: np.ndarray, boxes: pd.DataFrame):
        """Patches (n, P, P) of the classified boxes, their top left corners
        (n, 2) and a boolean mask (len(boxes),) of them, P = max_box_side."""
        size = self.max_box_side
        h, w = frame.shape[:2]
        if size > min(h, w):
            raise ValueError(f'max_box_side {size} is larger than the frame {frame.shape}.')
        coords = boxes[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.float64)
        valid = np.zeros(len(boxes), bool)
        patches, corners = [], []
        for k, (xtl, ytl, xbr, ybr) in enumerate(coords):
            if not np.all(np.isfinite((xtl, ytl, xbr, ybr))) or xbr <= xtl or ybr <= ytl:
                continue
            x0, y0 = max(int(np.floor(xtl)), 0), max(int(np.floor(ytl)), 0)
            x1, y1 = min(int(np.ceil(xbr)), w), min(int(np.ceil(ybr)), h)
            if x1 <= x0 or y1 <= y0 or max(x1 - x0, y1 - y0) > size:
                continue
            px = min(max((x0 + x1) // 2 - size // 2, 0), w - size)
            py = min(max((y0 + y1) // 2 - size // 2, 0), h - size)
            patches.append(frame[py:py + size, px:px + size].astype(np.float32))
            corners.append((px, py))
            valid[k] = True
        if not patches:
            return np.zeros((0, size, size), np.float32), np.zeros((0, 2)), valid
        return np.stack(patches), np.asarray(corners, float), valid

    def net_inputs(self, frame: np.ndarray, boxes: pd.DataFrame) -> tuple:
        """Model inputs {name: array} of the classified boxes and their mask."""
        patches, corners, valid = self.patches(frame, boxes)
        sel = boxes[valid]
        cx = ((sel['xtl'] + sel['xbr']) / 2).to_numpy(float)
        cy = ((sel['ytl'] + sel['ybr']) / 2).to_numpy(float)
        centres = np.stack([cx, cy], axis=1) - corners
        if self.rotate:
            alpha = np.arctan2(cy - self.frame_centre[1], cx - self.frame_centre[0]) + np.pi / 2
        else:
            alpha = np.zeros(len(sel))
        feed = {'crop': sample_rotated(patches, centres, alpha, self.crop)[..., None]}
        if self.box_features:
            feed['box_features'] = box_features(sel, self.box_features,
                                                self.frame_centre).astype(np.float32)
        return feed, valid

    def probabilities(self, frame: np.ndarray, boxes: pd.DataFrame):
        """P(lying) per box (NaN if not classified) and the mask of the classified ones."""
        feed, valid = self.net_inputs(frame, boxes)
        prob = np.full(len(boxes), np.nan)
        if valid.any():
            prob[valid] = self._session.run(None, feed)[0].ravel()
        return prob, valid

    def classify(self, frame: np.ndarray, boxes: pd.DataFrame) -> pd.DataFrame:
        """Copy of boxes with pose_score and pose_label (see module doc)."""
        boxes = boxes.copy()
        prob, valid = self.probabilities(frame, boxes)
        boxes['pose_score'] = prob - self.threshold
        boxes['pose_label'] = np.where(valid, (prob >= self.threshold).astype(int), -1)
        return boxes

    def __call__(self, boxes: pd.DataFrame, frame: dict):
        """frame['frame'] (H, W) or (H, W, 1), e.g. of NetInput."""
        x = np.asarray(frame['frame'])
        if x.ndim == 3 and x.shape[-1] == 1:
            x = x[..., 0]
        return self.classify(x, boxes)

    def save(self):
        params = {'name': self.name,
                  'model_file': self.model_file,
                  'crop': self.crop,
                  'rotate': self.rotate,
                  'frame_centre': list(self.frame_centre),
                  'box_features': self.box_features,
                  'max_box_side': self.max_box_side,
                  'threshold': self.threshold,
                  'positive_label': self.positive_label,
                  'input': self.input}
        if self.preprocessing is not None:
            params['preprocessing'] = self.preprocessing
        return params
