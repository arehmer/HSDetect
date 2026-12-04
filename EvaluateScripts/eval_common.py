# -*- coding: utf-8 -*-
"""Helpers shared by the evaluation scripts."""
import os
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np

from hsdetect.cv.inf_engines import InferenceEngine
from hsdetect.engine_io import find_engine_params_file, load_engine_params

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / 'DetectionModels'
FREE_CORES = 2             # cores left free when models run in parallel

warnings.filterwarnings('ignore', message='Background not established')


def list_models() -> list:
    """All model folders in MODEL_DIR; exits if any of them does not build
    (e.g. a parameter missing in its JSON)."""
    models = sorted(p for p in MODEL_DIR.iterdir() if p.is_dir())
    if not models:
        raise SystemExit(f'No models in {MODEL_DIR}')
    errors = []
    for model in models:
        try:
            InferenceEngine(**load_engine_params(find_engine_params_file(model)))
        except Exception as e:
            errors.append(f'{model.name}: {type(e).__name__}: {e}')
    if errors:
        raise SystemExit('Models that do not build:\n  ' + '\n  '.join(errors))
    return models


def limit_cores(n: int):
    """Binds this process (and processes it starts) to the first n logical cores."""
    if sys.platform == 'win32':
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << n) - 1):
            warnings.warn('Could not set the CPU affinity')
    else:
        os.sched_setaffinity(0, range(n))


def map_models(fn, models: list) -> list:
    """fn(model) for every model, one process per model. The processes are
    bound to all but FREE_CORES logical cores (ONNX Runtime and numpy start
    their own threads, so limiting the process count alone is not enough)."""
    from concurrent.futures import ProcessPoolExecutor
    cores = max(1, (os.cpu_count() or 1) - FREE_CORES)
    limit_cores(cores)
    with ProcessPoolExecutor(max_workers=min(len(models), cores)) as pool:
        return list(pool.map(fn, models))


def load_video(path: Path):
    with h5py.File(path, 'r') as f:
        return f['frames'][:], f['frame_index'][:]


def _decoder(model_dir: Path) -> dict:
    params = load_engine_params(find_engine_params_file(model_dir))
    return [e for e in params['engines'] if e['name'] == 'YOLO_EnDecode_Engine'][0]


def decoder_conf(model_dir: Path) -> float:
    """conf_threshold of the model's YOLO_EnDecode_Engine."""
    return float(_decoder(model_dir)['conf_threshold'])


def decoder_grid(model_dir: Path) -> tuple:
    """(grid_h, grid_w) of the model's YOLO_EnDecode_Engine."""
    return tuple(int(v) for v in _decoder(model_dir)['yolo_grid_size'])


def model_label(name: str, conf: float) -> str:
    return f'{name} (conf {conf:g})'


def input_channels(model_dir: Path) -> list:
    """Channel names of the NetInput engine, ['input'] without one."""
    params = load_engine_params(find_engine_params_file(model_dir))
    net = [e for e in params['engines'] if e['name'] == 'NetInput']
    return list(net[0]['channels']) if net else ['input']


BOX_COLS = ('xtl', 'ytl', 'xbr', 'ybr', 'conf', 'cell_y', 'cell_x', 'anchor_idx')


def _boxes(df, cols=BOX_COLS) -> np.ndarray:
    return df[list(cols)].to_numpy(float) if len(df) else np.zeros((0, len(cols)))


def iter_pipeline(model_dir: Path, frames, index):
    """Yields (frame_index, detections (n, 8) of x1, y1, x2, y2, conf,
    cell_y, cell_x, anchor, network input (H, W, C), outside mask (H, W) or
    None, rejected (m, 9): the same columns plus blob IoU) per frame. Rejected
    are the decoder boxes BgBoxFilter removed (none without BgBoxFilter).
    frame_index is the last 'idx' in the chain (temporal filters delay it).
    Frames for which any engine yields None (e.g. background not yet
    established) and repeated indices (filter warm-up) are skipped. The last
    engine of the JSON yields the boxes."""
    params = load_engine_params(find_engine_params_file(model_dir))
    output = params['engines'][-1]['name']
    engine = InferenceEngine(**params)
    last = -1
    for frame, k in zip(frames, index):
        out = engine.step(frame, int(k))
        if any(v is None for v in out.values()):
            continue
        stages = [v for v in out.values() if isinstance(v, dict) and 'idx' in v]
        idx = int(stages[-1]['idx'])
        if idx <= last:
            continue
        last = idx
        det = out[output]
        net = out.get('NetInput', stages[-1])['frame']
        mask = out['ZeroCorners']['frame'] == 0 if 'ZeroCorners' in out else None
        rejected = np.zeros((0, len(BOX_COLS) + 1))
        if 'BgBoxFilter' in out:
            dec = out['YOLO_EnDecode_Engine']
            removed = dec.loc[~dec.index.isin(det.index)].copy()
            if len(removed):
                removed['blob_iou'] = engine['BgBoxFilter'].blob_iou(removed,
                                                                     out['BackgroundSub'])
                rejected = _boxes(removed, BOX_COLS + ('blob_iou',))
        yield idx, _boxes(det), net if net.ndim == 3 else net[..., None], mask, rejected


def run_pipeline(model_dir: Path, frames, index) -> dict:
    """Detections {frame_index: (n, 8)}, see iter_pipeline."""
    return {k: det for k, det, *_ in iter_pipeline(model_dir, frames, index)}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)
