# -*- coding: utf-8 -*-
"""Pipeline of the viewer and the style its boxes are drawn in."""

from pathlib import Path

import numpy as np

from hsdetect import build_engine
from hsdetect.cv.tracktors import Tracktor
from hsdetect.engine_io import find_engine_params_file, load_engine_params

# BGR colors
GREEN, RED, GRAY, YELLOW = (0, 255, 0), (0, 0, 255), (160, 160, 160), (0, 255, 255)


class Pipeline:
    """Engine built from the parameter file in a model folder, with one call
    per frame returning (frame to show, boxes). bgsub: frame minus background
    of the last call, None without a valid background."""

    BACKGROUND_ENGINES = ('BackgroundSub', 'BackSub')

    def __init__(self, folder: Path):
        self.folder = folder
        self.engine = build_engine(**load_engine_params(find_engine_params_file(folder)))
        self.is_tracktor = isinstance(self.engine, Tracktor)
        self.SensorType = self.engine.SensorType
        self.bgsub = None

    def __call__(self, frame: np.ndarray, idx: int):
        if self.is_tracktor:
            res = self.engine.process({'frame': frame, 'idx': idx})
            bg = res.get('bg')
            self.bgsub = None if bg is None else \
                np.asarray(res['frame_pre'], np.float32) - bg
            return res['frame_pre'], res['detections']
        res = self.engine(frame, idx)
        sub = next((res[n] for n in self.BACKGROUND_ENGINES if res.get(n) is not None), None)
        self.bgsub = None if sub is None else sub['frame']
        last = self.engine.engine_names[-1]
        boxes = res[last]
        if boxes is not None and 'pose_score' in boxes:
            # pose_score is P(lying) - threshold of the classifier
            threshold = self.engine.get_engine(last).threshold
            boxes = boxes.assign(pose_prob=boxes['pose_score'] + threshold)
        return frame, boxes


def box_style(box) -> tuple:
    """Color, text above the box (detection) and text inside it
    (classification) of one box, depending on which engine produced it."""
    if hasattr(box, 'track'):                   # HSv01 track
        return (GREEN if box.confirmed else GRAY), f'{box.track} {box.score:.1f}', ''
    detection = f'{box.conf:.2f}'
    if hasattr(box, 'pose_label'):              # YOLO + PatchPoseClassifier
        if box.pose_label == 1:
            return RED, detection, f'lying {box.pose_prob:.2f}'
        if box.pose_label == 0:
            return GREEN, detection, f'not lying {1 - box.pose_prob:.2f}'
        return GRAY, detection, '?'
    return YELLOW, detection, ''                # YOLO detection
