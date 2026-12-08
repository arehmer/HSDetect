"""Detection and track DataFrames and box operations on them."""

import numpy as np
import pandas as pd


# Columns and dtypes of a detection DataFrame. Missing values are -99.
DETECT_COLUMNS = {'idx': np.int64,
                  'xtl': np.int64,
                  'ytl': np.int64,
                  'xbr': np.int64,
                  'ybr': np.int64,
                  'w': np.int64,
                  'h': np.int64,
                  'image_id': np.int64,
                  'score': np.float64,
                  'track': np.int64,
                  'strikes': np.int64,
                  'label': np.int64,
                  'IoU_max': np.float64,
                  'IoU_idxmax': np.int64,
                  'detector_idx': np.int64}

# Columns and dtypes of a track DataFrame.
TRACK_COLUMNS = {'idx': np.int64,
                 'xtl': np.int64,
                 'ytl': np.int64,
                 'xbr': np.int64,
                 'ybr': np.int64,
                 'w': np.int64,
                 'h': np.int64,
                 'image_id': np.int64,
                 'score': np.float64,
                 'track': np.int64,
                 'confirmed': bool,
                 'pos_detections': np.int64,
                 'neg_detections': np.int64,
                 'strikes': np.int64,
                 'label': np.int64,
                 'IoU_max': np.float64,
                 'IoU_idxmax': np.int64}

TRACK_DEFAULTS = {'confirmed': False,
                  'pos_detections': 0,
                  'neg_detections': 0,
                  'strikes': 0}


def _to_schema(df, columns: dict, defaults: dict) -> pd.DataFrame:
    if df is None:
        df = pd.DataFrame()
    elif isinstance(df, pd.Series):
        df = df.to_frame().T
    out = pd.DataFrame(index=range(len(df)))
    for col, dtype in columns.items():
        if col in df.columns:
            out[col] = df[col].to_numpy()
        else:
            out[col] = defaults.get(col, -99)
        out[col] = out[col].astype(dtype)
    return out


def to_detect_frame(df: pd.DataFrame | pd.Series | None = None) -> pd.DataFrame:
    """Detection DataFrame with the columns of DETECT_COLUMNS, missing columns
    set to -99. Other columns are dropped, the index is reset."""
    return _to_schema(df, DETECT_COLUMNS, {})


def to_track_frame(df: pd.DataFrame | pd.Series | None = None) -> pd.DataFrame:
    """Track DataFrame with the columns of TRACK_COLUMNS."""
    return _to_schema(df, TRACK_COLUMNS, TRACK_DEFAULTS)


def box_IoU(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Pairwise IoU of boxes given as (n, 4) arrays xtl, ytl, xbr, ybr, where
    xbr and ybr are exclusive. Returns an (n1, n2) float32 matrix; pairs with
    an empty union get 0.
    """
    b1 = np.asarray(boxes1, dtype=np.int64).reshape(-1, 4)
    b2 = np.asarray(boxes2, dtype=np.int64).reshape(-1, 4)
    tl = np.maximum(b1[:, None, :2], b2[None, :, :2])
    br = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area1 = np.prod(b1[:, 2:] - b1[:, :2], axis=1)
    area2 = np.prod(b2[:, 2:] - b2[:, :2], axis=1)
    union = area1[:, None] + area2[None, :] - inter
    iou = np.zeros(union.shape, dtype=np.float32)
    np.divide(inter, union, out=iou, where=union > 0, casting='unsafe')
    return iou


def _boxes(df: pd.DataFrame) -> np.ndarray:
    return df[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.int64)


def NMS(df: pd.DataFrame, IoU_thresh: float) -> pd.DataFrame:
    """
    Non-maximum suppression: a box is removed if a box with a higher score
    has an IoU > IoU_thresh with it. Rows keep their original order.
    """
    n = len(df)
    if n == 0:
        return df
    iou = box_IoU(_boxes(df), _boxes(df))
    order = np.argsort(-df['score'].to_numpy(), kind='stable')
    keep = np.ones(n, dtype=bool)
    for k, i in enumerate(order):
        if not keep[i]:
            continue
        rest = order[k+1:]
        keep[rest[iou[i, rest] > np.float32(IoU_thresh)]] = False
    return df.iloc[np.flatnonzero(keep)].reset_index(drop=True)


def filter_nested(df: pd.DataFrame) -> pd.DataFrame:
    """Removes every box that lies completely inside another box."""
    n = len(df)
    if n == 0:
        return df
    b = _boxes(df)
    inside = ((b[:, None, 0] >= b[None, :, 0]) & (b[:, None, 1] >= b[None, :, 1]) &
              (b[:, None, 2] <= b[None, :, 2]) & (b[:, None, 3] <= b[None, :, 3]))
    np.fill_diagonal(inside, False)
    return df.iloc[np.flatnonzero(~inside.any(axis=1))].reset_index(drop=True)
