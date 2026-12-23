"""
SklearnPoseClassifier: lying / not lying per person box, classified by a
scikit-learn model from trained_classifiers.joblib (HSDetectTrain/
PoseClassification, train.py). Features in the order the file lists them:

    box features    geometry of the box, see radial_pose_classifier.box_features
    patch features  warm pixels of the box in the background-subtracted frame:
        elong        log(major / minor axis) of the warm region, >= 0
        body_radial  elong * cos(2 * (body axis - direction from the frame
                     centre)), 0 at the centre itself
        fill         warm pixels / box pixels
        contrast     90th percentile of the box - background [dK]

Patch of a box: the patch_size x patch_size window centred on the box and
moved into the frame. Boxes with a side above patch_size are not classified.
Background of a box: median of a ring px wide ring around it in the patch;
a pixel is warm if it exceeds the background by more than warm_dk. The warm
region is the largest 8-connected one in the box.

Results are added as columns, as by PatchPoseClassifier:
    pose_score : P(lying) - threshold, >= 0 means lying
    pose_label : 1 = lying, 0 = not lying, -1 = box not classified

In an InferenceEngine its inputs are the boxes and the output of
BackgroundSub (frame - background).
"""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from hsdetect import Engine
from hsdetect.cv.boxes import box_coords
from hsdetect.dl.radial_pose_classifier import FEATURES as BOX_FEATURES, box_features

IS_ENGINE_MODULE = True

PATCH_FEATURES = ('elong', 'body_radial', 'fill', 'contrast')
_ESTIMATOR_KEY = '__estimator__'


def build_sklearn_pose_classifier_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'SklearnPoseClassifier':
        return SklearnPoseClassifier(**kwargs)
    raise TypeError(f'Unknown sklearn pose classifier {name}!')


def _from_plain(obj):
    """Lists, tuples and dicts with stored estimators -> with estimators."""
    if isinstance(obj, dict):
        if set(obj) == {_ESTIMATOR_KEY}:
            return estimator_from_dict(obj[_ESTIMATOR_KEY])
        return {k: _from_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_plain(o) for o in obj]
    if isinstance(obj, tuple):
        return tuple(_from_plain(o) for o in obj)
    return obj


def estimator_from_dict(d: dict):
    """{'class', 'params', 'fitted'} -> fitted scikit-learn estimator."""
    module_name, _, class_name = d['class'].rpartition('.')
    cls = getattr(importlib.import_module(module_name), class_name)
    est = cls(**_from_plain(d['params']))
    est.__setstate__(_from_plain(d['fitted']))
    return est


def cut_patches(frame: np.ndarray, boxes: pd.DataFrame, size: int):
    """Patches (n, size, size) of the boxes that fit, their top left corners
    (n, 2) and a boolean mask (len(boxes),) of them."""
    h, w = frame.shape[:2]
    if size > min(h, w):
        raise ValueError(f'patch_size {size} is larger than the frame {frame.shape}.')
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
        patches.append(frame[py:py + size, px:px + size])
        corners.append((px, py))
        valid[k] = True
    if not patches:
        return np.zeros((0, size, size)), np.zeros((0, 2), int), valid
    return np.stack(patches), np.asarray(corners, int), valid


def warm_pixels(patch: np.ndarray, box: tuple, ring: int, warm_dk: float):
    """(inner, mask, excess) of one patch, all (P, P): pixels of the box,
    largest 8-connected warm region in it, pixel - background.
    box = (x0, y0, x1, y1) in patch pixels. Background: median of the ring
    around the box, or of the patch border if the box leaves no ring."""
    p = patch.astype(float)
    x0, y0, x1, y1 = box
    inner = np.zeros(p.shape, bool)
    inner[y0:y1, x0:x1] = True
    outer = np.zeros(p.shape, bool)
    outer[max(y0 - ring, 0):y1 + ring, max(x0 - ring, 0):x1 + ring] = True
    outer &= ~inner
    if not outer.any():
        outer = np.ones(p.shape, bool)
        outer[1:-1, 1:-1] = False
    excess = p - np.median(p[outer])
    labels, n = ndimage.label((excess > warm_dk) & inner, structure=np.ones((3, 3)))
    mask = labels == (np.argmax(np.bincount(labels.ravel())[1:]) + 1) if n else labels > 0
    return inner, mask, excess


def patch_features(boxes: pd.DataFrame, patches: np.ndarray, corners: np.ndarray,
                   names: list, centre: tuple, ring: int, warm_dk: float) -> np.ndarray:
    """(N, len(names)) patch features (module doc) of the boxes, row i <->
    patches[i] with top left corner corners[i]."""
    if not len(names):
        return np.zeros((len(boxes), 0))
    x0 = np.round(boxes['xtl'].to_numpy(float) - corners[:, 0]).astype(int)
    y0 = np.round(boxes['ytl'].to_numpy(float) - corners[:, 1]).astype(int)
    # At least one pixel per side
    x1 = np.maximum(np.round(boxes['xbr'].to_numpy(float) - corners[:, 0]).astype(int), x0 + 1)
    y1 = np.maximum(np.round(boxes['ybr'].to_numpy(float) - corners[:, 1]).astype(int), y0 + 1)
    dx = ((boxes['xtl'] + boxes['xbr']) / 2).to_numpy(float) - centre[0]
    dy = ((boxes['ytl'] + boxes['ybr']) / 2).to_numpy(float) - centre[1]
    phi, at_centre = np.arctan2(dy, dx), (dx == 0) & (dy == 0)
    out = np.zeros((len(patches), len(PATCH_FEATURES)))
    for i, patch in enumerate(patches):
        inner, mask, excess = warm_pixels(patch, (x0[i], y0[i], x1[i], y1[i]), ring, warm_dk)
        out[i, 3] = np.percentile(excess[inner], 90)
        if not mask.any():
            continue
        yy, xx = np.nonzero(mask)
        w = excess[yy, xx]
        mx, my = np.average(xx, weights=w), np.average(yy, weights=w)
        # + 1/12: variance of one pixel, so a one pixel wide region has a finite minor axis
        cxx = np.average((xx - mx) ** 2, weights=w) + 1 / 12
        cyy = np.average((yy - my) ** 2, weights=w) + 1 / 12
        cxy = np.average((xx - mx) * (yy - my), weights=w)
        root = np.hypot((cxx - cyy) / 2, cxy)
        major, minor = (cxx + cyy) / 2 + root, (cxx + cyy) / 2 - root
        theta = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
        out[i, 0] = 0.5 * np.log(major / minor)
        out[i, 1] = 0.0 if at_centre[i] else out[i, 0] * np.cos(2 * (theta - phi[i]))
        out[i, 2] = mask.sum() / inner.sum()
    return out[:, [PATCH_FEATURES.index(n) for n in names]]


class SklearnPoseClassifier(Engine):

    name = 'SklearnPoseClassifier'

    def __init__(self, model_file, model_name: str = None, ring: int = 3,
                 warm_dk: float = 10.0, patch_size: int = 64, SensorType=None):
        """
        model_file  trained_classifiers.joblib
        model_name  one of its models; None: the one selected on CV
        ring, warm_dk, patch_size  as in the training (config.py RING,
                    WARM_DK, PATCH_SIZE)
        """
        import joblib

        self.SensorType = SensorType
        self.model_file = model_file
        bundle = joblib.load(model_file)
        self.model_name = model_name or bundle['selected_on_cv']
        if self.model_name not in bundle['models']:
            raise ValueError(f'No model {self.model_name!r} in {model_file}; '
                             f'available: {list(bundle["models"])}')
        entry = bundle['models'][self.model_name]
        self.features = list(bundle['features'])
        unknown = [f for f in self.features if f not in BOX_FEATURES + PATCH_FEATURES]
        if unknown:
            raise ValueError(f'Unknown features {unknown} in {model_file}.')
        self.threshold = float(entry['threshold'])
        self.positive_label = bundle.get('positive_label', 'lying')
        w, h = bundle.get('frame_size', (160, 120))
        self.frame_centre = (w / 2, h / 2)
        self.ring = int(ring)
        self.warm_dk = float(warm_dk)
        self.patch_size = int(patch_size)
        # Not a parameter, so save() does not store it
        self.estimator = estimator_from_dict(entry['estimator'])
        if self.estimator.n_features_in_ != len(self.features):
            raise ValueError(f'Model expects {self.estimator.n_features_in_} features, '
                             f'the file lists {len(self.features)}.')

    def feature_matrix(self, frame: np.ndarray, boxes: pd.DataFrame) -> tuple:
        """(X, valid): features (n, F) in the order of self.features of the
        classified boxes and a boolean mask (len(boxes),) of them."""
        patches, corners, valid = cut_patches(frame, boxes, self.patch_size)
        sel = boxes[valid]
        box_names = [f for f in self.features if f in BOX_FEATURES]
        patch_names = [f for f in self.features if f in PATCH_FEATURES]
        columns = dict(zip(box_names, box_features(box_coords(sel), box_names, self.frame_centre).T))
        columns.update(zip(patch_names, patch_features(
            sel, patches, corners, patch_names, self.frame_centre, self.ring,
            self.warm_dk).T))
        X = np.stack([columns[f] for f in self.features], axis=1) if len(sel) \
            else np.zeros((0, len(self.features)))
        return X, valid

    def probabilities(self, frame: np.ndarray, boxes: pd.DataFrame) -> tuple:
        """(P(lying) per box, NaN if not classified; mask of classified boxes)."""
        X, valid = self.feature_matrix(frame, boxes)
        prob = np.full(len(boxes), np.nan)
        if len(X):
            # The training encodes lying as 1
            positive = int(np.flatnonzero(self.estimator.classes_ == 1)[0])
            prob[valid] = self.estimator.predict_proba(X)[:, positive]
        return prob, valid

    def classify(self, frame: np.ndarray, boxes: pd.DataFrame) -> pd.DataFrame:
        """Copy of boxes with pose_score and pose_label (see module doc)."""
        boxes = boxes.copy()
        prob, valid = self.probabilities(frame, boxes)
        boxes['pose_score'] = prob - self.threshold
        boxes['pose_label'] = np.where(valid, (prob >= self.threshold).astype(int), -1)
        return boxes

    def __call__(self, boxes: pd.DataFrame, frame: dict):
        """frame['frame'] (H, W) or (H, W, 1) of BackgroundSub."""
        x = np.asarray(frame['frame'])
        if x.ndim == 3 and x.shape[-1] == 1:
            x = x[..., 0]
        return self.classify(x, boxes)

    def save(self):
        return {'name': self.name,
                'model_file': Path(self.model_file).as_posix(),
                'model_name': self.model_name,
                'ring': self.ring,
                'warm_dk': self.warm_dk,
                'patch_size': self.patch_size}
