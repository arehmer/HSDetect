# -*- coding: utf-8 -*-
"""
Created on Thu Jan 26 09:54:07 2023

@author: Rehmer
"""

# import pandas as pd
# import pickle as pkl
# from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from hspy.tparray import TPArray

# from .gradient import  ConvolutionFilter
# from hsdetect.cv.misc import pd_IoU 
# from eval_measures import IoU

from hsdetect import Engine
from hsdetect.cv import boxes

# Marker identifying this .py as a module containing engines
IS_ENGINE_MODULE = True

def build_postprocessing_engine(**kwargs):
    name = kwargs.pop('name')
    if name == 'BoxRescale':
        return BoxRescale(**kwargs)
    elif name == 'BgBoxFilter':
        return BgBoxFilter(**kwargs)
    elif name == 'PostprocEngineNMS':
        return PostprocEngineNMS(**kwargs)
    else:
        raise Exception('Preprocessing Engine ' + name + ' not known!')

import ast    
   
def get_classes():
    with open(__file__, 'r') as f:
        tree = ast.parse(f.read(), filename=__file__)
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]

class PostprocEngine(Engine):
    
    @property
    def SensorType(self):
        return self._SensorType
    @SensorType.setter
    def SensorType(self,SensorType:int):
        self._SensorType = SensorType
    
    def save(self):
        """
        Overrides standard save method, which only stores attributes, but 
        is not capable of storing objects which have a save() method of 
        their own.

        Returns
        -------
        None.

        """
        
        attr_dict = {}
        
        for attr_name in dir(self):
            # get the attribute *on the class*, not the instance
            attr = getattr(self.__class__, attr_name, None)
        
            # check if it's a property
            if isinstance(attr, property):
                
                # Retrieve the value of the property attr
                attr_val = getattr(self, attr_name)
                
                # If the property has a save() method, save the return value of
                # that method
                if hasattr(attr_val, "save") and callable(attr_val.save):
                    attr_dict[attr_name] = attr_val.save()
                else:
                    attr_dict[attr_name] = attr_val
                
        # Append name
        attr_dict['name'] = self.name
                
        return attr_dict


def shrink_geometry(w: int, h: int, factor: float):
    """Geometry realized by shrink_and_center(): the content size is rounded and
    the offset floor-divided, so the per-axis scales differ from `factor` and
    from each other. Both ShrinkCenter and BoxRescale must use THESE values."""
    new_w = max(1, int(round(w * factor)))
    new_h = max(1, int(round(h * factor)))
    left  = (w - new_w) // 2
    top   = (h - new_h) // 2
    return left, top, new_w / w, new_h / h
    
class BoxRescale(PostprocEngine):
    """Maps annotations from ShrinkCenter's canvas coordinates back to sensor
    coordinates. Must be configured with the SAME factor as ShrinkCenter."""

    name = 'BoxRescale'

    def __init__(self, **attr_dict):
        self.SensorType = attr_dict['SensorType']
        self.factor = attr_dict['factor']
        self.drop_outside = attr_dict['drop_outside']
        self._tparray = TPArray(SensorType=self.SensorType)

    @property
    def factor(self):
        return self._factor

    @factor.setter
    def factor(self, factor: float):
        self._factor = float(factor)

    @property
    def drop_outside(self):
        return self._drop_outside

    @drop_outside.setter
    def drop_outside(self, drop_outside: bool):
        self._drop_outside = bool(drop_outside)

    def __call__(self, annotations: pd.DataFrame) -> pd.DataFrame:
        w, h = self._tparray.width, self._tparray.height
        left, top, sx, sy = shrink_geometry(w, h, self.factor)

        annot = annotations.copy()
        if len(annot) == 0 or self.factor == 1.0:
            return annot                      # preserves columns and index name

        if self.drop_outside:
            # A detection whose centre lies in the zero border cannot be a real
            # object -- it is a padding artifact. Filter BEFORE rescaling.
            cx = (annot['xtl'] + annot['xbr']) / 2.0
            cy = (annot['ytl'] + annot['ybr']) / 2.0
            keep = (cx.between(left, left + round(w*self.factor)) &
                    cy.between(top,  top  + round(h*self.factor)))
            annot = annot.loc[keep]
            if len(annot) == 0:
                return annot

        annot[['xtl','xbr']] = (annot[['xtl','xbr']] - left) / sx
        annot[['ytl','ybr']] = (annot[['ytl','ybr']] - top)  / sy
        annot['w'] = annot['w'] / sx
        annot['h'] = annot['h'] / sy
        return annot


class BgBoxFilter(PostprocEngine):
    """Keeps only detections that match a foreground blob.

    Foreground: |frame - background| >= fg_thresh (dK), dilated by fg_dilate
    pixels. A box is kept if its IoU with the bounding rectangle of any
    8-connected foreground blob is >= min_iou. InferenceEngine passes the
    output of BackgroundSub as second argument (see extra_inputs); without an
    established background the boxes are returned unchanged.
    """

    name = 'BgBoxFilter'
    extra_inputs = ('BackgroundSub',)

    def __init__(self, **attr_dict):
        self.SensorType = attr_dict['SensorType']
        self.fg_thresh = attr_dict['fg_thresh']
        self.fg_dilate = attr_dict['fg_dilate']
        self.min_iou = attr_dict['min_iou']

    @property
    def fg_thresh(self):
        return self._fg_thresh

    @fg_thresh.setter
    def fg_thresh(self, fg_thresh):
        self._fg_thresh = float(fg_thresh)

    @property
    def fg_dilate(self):
        return self._fg_dilate

    @fg_dilate.setter
    def fg_dilate(self, fg_dilate):
        self._fg_dilate = int(fg_dilate)

    @property
    def min_iou(self):
        return self._min_iou

    @min_iou.setter
    def min_iou(self, min_iou):
        self._min_iou = float(min_iou)

    def blobs(self, bgsub: np.ndarray) -> np.ndarray:
        """Bounding rectangles (n, 4) x1, y1, x2, y2 of the foreground blobs
        of the signed frame - background."""
        fg = (np.abs(bgsub) >= self.fg_thresh).astype(np.uint8)
        if self.fg_dilate > 0:
            size = 2 * self.fg_dilate + 1
            fg = cv2.dilate(fg, np.ones((size, size), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        x, y, w, h = stats[1:, :4].T.astype(np.float64)
        return np.stack([x, y, x + w, y + h], axis=1)

    def blob_iou(self, annotations: pd.DataFrame, bg_out: dict):
        """Per box the highest IoU with a foreground blob rectangle, None
        without an established background."""
        frame = None if bg_out is None else bg_out.get('frame')
        if frame is None:
            return None
        bgsub = frame[..., 0] if frame.ndim == 3 else frame
        boxes = annotations[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.float64)
        blobs = self.blobs(np.asarray(bgsub, dtype=np.float32))
        if len(boxes) == 0 or len(blobs) == 0:
            return np.zeros(len(boxes))
        tl = np.maximum(boxes[:, None, :2], blobs[None, :, :2])
        br = np.minimum(boxes[:, None, 2:], blobs[None, :, 2:])
        inter = np.prod(np.clip(br - tl, 0, None), axis=2)
        area_a = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        area_b = np.prod(blobs[:, 2:] - blobs[:, :2], axis=1)
        return (inter / (area_a[:, None] + area_b[None, :] - inter)).max(axis=1)

    def __call__(self, annotations: pd.DataFrame, bg_out: dict = None) -> pd.DataFrame:
        if len(annotations) == 0:
            return annotations
        iou = self.blob_iou(annotations, bg_out)
        if iou is None:
            return annotations
        return annotations.loc[iou >= self.min_iou]


class PostprocEngineNMS(PostprocEngine):
    """Keeps the boxes of one class label, applies non-maximum suppression
    and optionally removes boxes that lie inside another box."""

    name = 'PostprocEngineNMS'

    def __init__(self, **attr_dict):
        self.IoU_thresh = attr_dict.pop('IoU_thresh', 0.7)
        self.filter_nested = attr_dict.pop('filter_nested', True)

    def save(self):
        return {'IoU_thresh': self.IoU_thresh,
                'filter_nested': self.filter_nested,
                'name': self.name}

    @property
    def IoU_thresh(self):
        return self._IoU_thresh

    @IoU_thresh.setter
    def IoU_thresh(self, IoU_thresh: float):
        self._IoU_thresh = float(IoU_thresh)

    @property
    def filter_nested(self):
        return self._filter_nested

    @filter_nested.setter
    def filter_nested(self, filter_nested: bool):
        self._filter_nested = bool(filter_nested)

    def process(self, bboxes: pd.DataFrame, label: int) -> pd.DataFrame:
        bboxes = bboxes.loc[bboxes['label'] == label].reset_index(drop=True)
        bboxes = boxes.NMS(bboxes, self.IoU_thresh)
        if self.filter_nested:
            bboxes = boxes.filter_nested(bboxes)
        return bboxes
