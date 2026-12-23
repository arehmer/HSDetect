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


def box_coords(boxes: pd.DataFrame) -> np.ndarray:
    """(n, 4) float64 array xtl, ytl, xbr, ybr of a box DataFrame."""
    return np.stack([boxes[c].to_numpy(np.float64)
                     for c in ('xtl', 'ytl', 'xbr', 'ybr')], axis=1)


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


class _MinHeap:
    """Binary min-heap over the values A[0:n] that keeps A in place and
    tracks positions, so that A[i] can be changed and the heap repaired."""

    def __init__(self, A: list):
        self.A = A
        self.size = len(A)
        self.I = list(range(self.size))     # heap position -> index into A
        self.R = list(range(self.size))     # index into A -> heap position
        for i in range(self.size // 2 - 1, -1, -1):
            self._down(i)

    def argmin(self) -> int:
        return self.I[0]

    def pop(self):
        self.size -= 1
        self.I[0] = self.I[self.size]
        self.R[self.I[0]] = 0
        self._down(0)

    def update(self, i: int, val: float):
        if val <= self.A[i]:
            self.update_leq(i, val)
        else:
            self.update_geq(i, val)

    def update_leq(self, i: int, val: float):
        self.A[i] = val
        self._up(self.R[i])

    def update_geq(self, i: int, val: float):
        self.A[i] = val
        self._down(self.R[i])

    def _h(self, k: int) -> float:
        return self.A[self.I[k]]

    def _swap(self, k: int, m: int):
        I, R = self.I, self.R
        I[k], I[m] = I[m], I[k]
        R[I[k]], R[I[m]] = k, m

    def _up(self, k: int):
        while k > 0:
            m = (k - 1) >> 1
            if not self._h(k) < self._h(m):
                break
            self._swap(k, m)
            k = m

    def _down(self, k: int):
        while True:
            m = 2 * k + 1
            if m >= self.size:
                break
            if self._h(m) >= self._h(k):
                m += 1
                if m >= self.size or self._h(m) >= self._h(k):
                    break
            elif m + 1 < self.size and self._h(m + 1) < self._h(m):
                m += 1
            self._swap(k, m)
            k = m


def _average_linkage(points: np.ndarray) -> list:
    """
    Average-linkage agglomerative clustering of points with Euclidean
    distance (generic algorithm of fastcluster, same merge order and tie
    breaking). Returns the N-1 merges as (node1, node2) pairs; the i-th merge
    creates node N + i.
    """
    N = len(points)
    diff = points[:, None, :] - points[None, :, :]
    D = np.sqrt((diff ** 2).sum(axis=2)).tolist()   # only D[i][j], i < j, is used

    mindist, n_nghbr = [], []
    for i in range(N - 1):
        row = D[i]
        j_min = i + 1
        for j in range(i + 2, N):
            if row[j] < row[j_min]:
                j_min = j
        mindist.append(row[j_min])
        n_nghbr.append(j_min)
    heap = _MinHeap(mindist)

    succ = list(range(1, N + 1)) + [0]
    pred = [0] + list(range(N))
    start = 0
    row_repr = list(range(N))
    members = [1] * N
    merges = []

    for step in range(N - 1):
        idx1 = heap.argmin()
        while mindist[idx1] < D[idx1][n_nghbr[idx1]]:
            j = succ[idx1]
            n_nghbr[idx1], best = j, D[idx1][j]
            j = succ[j]
            while j < N:
                if D[idx1][j] < best:
                    best, n_nghbr[idx1] = D[idx1][j], j
                j = succ[j]
            heap.update_geq(idx1, best)
            idx1 = heap.argmin()
        heap.pop()
        idx2 = n_nghbr[idx1]

        merges.append((row_repr[idx1], row_repr[idx2]))
        size1, size2 = members[idx1], members[idx2]
        members[idx2] += size1

        if idx1 == start:
            start = succ[idx1]
        else:
            succ[pred[idx1]] = succ[idx1]
            pred[succ[idx1]] = pred[idx1]
        succ[idx1] = 0
        row_repr[idx2] = N + step

        s = size1 / (size1 + size2)
        t = size2 / (size1 + size2)
        j = start
        while j < idx1:
            D[j][idx2] = s * D[j][idx1] + t * D[j][idx2]
            if n_nghbr[j] == idx1:
                n_nghbr[j] = idx2
            j = succ[j]
        while j < idx2:
            D[j][idx2] = s * D[idx1][j] + t * D[j][idx2]
            if D[j][idx2] < mindist[j]:
                heap.update_leq(j, D[j][idx2])
                n_nghbr[j] = idx2
            j = succ[j]
        if idx2 < N - 1:
            j = succ[idx2]
            n_nghbr[idx2] = j
            D[idx2][j] = s * D[idx1][j] + t * D[idx2][j]
            best = D[idx2][j]
            j = succ[j]
            while j < N:
                D[idx2][j] = s * D[idx1][j] + t * D[idx2][j]
                if D[idx2][j] < best:
                    best, n_nghbr[idx2] = D[idx2][j], j
                j = succ[j]
            heap.update(idx2, best)

    return merges


def cluster_boxes(corners: np.ndarray) -> np.ndarray:
    """
    Hierarchical clustering of boxes by their centers (average linkage).
    corners is an (n, 4) array xtl, ytl, xbr, ybr. Returns the boxes followed
    by the n-1 enclosing boxes of every merge in the cluster tree.
    """
    corners = np.asarray(corners, np.int64).reshape(-1, 4)
    if len(corners) < 2:
        return corners
    centers = 0.5 * (corners[:, :2] + corners[:, 2:]).astype(np.float64)
    out = list(map(tuple, corners))
    for a, b in _average_linkage(centers):
        ra, rb = out[a], out[b]
        out.append((min(ra[0], rb[0]), min(ra[1], rb[1]),
                    max(ra[2], rb[2]), max(ra[3], rb[3])))
    return np.array(out, np.int64)
