# -*- coding: utf-8 -*-
"""
Evaluates each model's inference chain against ground-truth annotations.
Every video in DATA_DIR and its subfolders needs a <stem>.json annotation
file (pandas 'table' JSON with frame_index, label, xtl, ytl, xbr, ybr).
Frames without annotations contain no person. Detections are the model
output at the conf_threshold of its JSON.

Each folder with videos is evaluated on its own, its results go to the same
folder below OUT_DIR: a CSV, a precision/recall/F1 chart, a precision-recall
plot of all models and one image per frame with a false alarm
(FailedImages/<model>/<video>/false_alarm) or a miss (.../missed).

    python EvaluateScripts/detection_evaluate_gt.py
"""
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from eval_common import (HERE, decoder_conf, decoder_grid, input_channels, iou_matrix,
                         iter_pipeline, list_models, load_video, map_models, model_label)

DATA_DIR = HERE / 'data'
IOU_THRESHOLD = 0.5        # min IoU between detection and GT box for a match
SAVE_ERROR_FRAMES = True
ERROR_SCALE = 4            # error image size = frame size * ERROR_SCALE
OUT_DIR = HERE / 'DetectionResults'   # <stem>.csv, <stem>_*.png, FailedImages/
OUT_STEM = 'detection_evaluate_gt'


def find_videos() -> dict:
    """{folder relative to DATA_DIR: videos} of all videos in DATA_DIR and its
    subfolders; exits if any annotation is missing."""
    videos = sorted(DATA_DIR.rglob('*.h5'))
    if not videos:
        raise SystemExit(f'No videos in {DATA_DIR}')
    missing = [str(v.relative_to(DATA_DIR)) for v in videos if not v.with_suffix('.json').exists()]
    if missing:
        raise SystemExit('Missing annotations (<video>.json) for:\n  ' + '\n  '.join(missing))
    folders = {}
    for v in videos:
        folders.setdefault(v.parent.relative_to(DATA_DIR), []).append(v)
    return folders


def load_gt(path: Path) -> dict:
    """{frame_index: boxes (n, 4)} of all person boxes."""
    df = pd.read_json(path, orient='table')
    df = df[df['label'] == 'person']
    return {int(k): g[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(float)
            for k, g in df.groupby('frame_index')}


def match(det: np.ndarray, gt: np.ndarray):
    """Greedy matching by descending conf. Returns per-detection and per-GT
    status ('tp' / 'fp', 'hit' / 'fn') and the counts tp, fp, fn."""
    det_status = np.full(len(det), 'fp', dtype=object)
    gt_status = np.full(len(gt), 'fn', dtype=object)
    if len(det) and len(gt):
        iou = iou_matrix(det[:, :4], gt)
        for i in np.argsort(-det[:, 4]):
            free = np.where(gt_status == 'fn', iou[i], -1)
            j = int(np.argmax(free))
            if free[j] >= IOU_THRESHOLD:
                gt_status[j] = 'hit'
                det_status[i] = 'tp'
    return (det_status, gt_status, int((det_status == 'tp').sum()),
            int((det_status == 'fp').sum()), int((gt_status == 'fn').sum()))


def scores(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * p * r / (p + r) if p + r else np.nan
    return {'precision': p, 'recall': r, 'f1': f1}


class ErrorFrameWriter:
    """Saves the network input channels side by side (inferno, pixels outside
    the detection area grey) with GT, detection and rejected boxes. Each
    detection is labelled with conf, grid cell (y, x) and anchor; its grid
    cell is shaded in the box colour."""
    COLORS = {'hit': '#2fbf4f', 'fn': '#ffd21f', 'tp': '#29c7e6', 'fp': '#ff3b3b',
              'rej': '#9a9a9a'}
    NAMES = {'hit': 'GT found', 'fn': 'GT missed (FN)', 'tp': 'detection (TP)',
             'fp': 'detection (FP)', 'rej': 'rejected (blob IoU)'}
    STYLES = {'hit': '--', 'fn': '--', 'tp': '-', 'fp': '-', 'rej': ':'}

    def __init__(self, channels: list, shape, grid):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt = plt
        self.cell = (shape[0] / grid[0], shape[1] / grid[1])   # cell (h, w) in pixels
        h, w = (s * ERROR_SCALE / 100 for s in shape)    # inches at 100 dpi
        n = len(channels)
        self.fig, axes = plt.subplots(1, n, figsize=(n * (w + 0.9), h + 0.9), dpi=100,
                                      squeeze=False)
        self.axes = axes[0]
        cmap = matplotlib.colormaps['inferno'].with_extremes(bad='grey')
        self.ims = []
        for ax, name in zip(self.axes, channels):
            im = ax.imshow(np.zeros(shape), cmap=cmap, interpolation='nearest')
            self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            ax.set_title(name, fontsize=9)
            ax.set_axis_off()
            self.ims.append(im)
        handles = [plt.Rectangle((0, 0), 1, 1, fill=False, lw=2, ec=self.COLORS[s],
                                 ls=self.STYLES[s]) for s in self.COLORS]
        self.fig.legend(handles, self.NAMES.values(), ncol=5, loc='upper center',
                        fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0))
        self.title = self.fig.suptitle('', y=0.93, fontsize=10)
        self.fig.tight_layout(rect=(0, 0, 1, 0.9))
        self.artists = []

    def save(self, paths: list, net_input, mask, title, det, det_status, gt, gt_status,
             rejected):
        for a in self.artists:
            a.remove()
        self.artists = []
        self.title.set_text(title)
        for c, (ax, im) in enumerate(zip(self.axes, self.ims)):
            channel = np.ma.masked_array(net_input[..., c], mask)
            im.set_data(channel)
            im.set_clim(channel.min(), channel.max())
            for box, s in zip(gt, gt_status):
                self._box(ax, box, s)
            for d in rejected:
                self._detection(ax, d, 'rej', f' / {d[8]:.2f}')
            for d, s in zip(det, det_status):
                self._detection(ax, d, s)
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fig.savefig(path)

    def _detection(self, ax, d, status, extra=''):
        """Box, label 'conf | y x a' and shaded grid cell of one detection."""
        cy, cx, a = (int(v) for v in d[5:8])
        self._box(ax, d[:4], status, f'{d[4]:.2f}{extra} | y{cy} x{cx} a{a}')
        ch, cw = self.cell
        self.artists.append(ax.add_patch(self.plt.Rectangle(
            (cx * cw - 0.5, cy * ch - 0.5), cw, ch, fc=self.COLORS[status], alpha=0.45,
            ec=self.COLORS[status], lw=1.0)))

    def _box(self, ax, box, status, label=None):
        x1, y1, x2, y2 = box
        color = self.COLORS[status]
        rect = self.plt.Rectangle((x1 - 0.5, y1 - 0.5), x2 - x1, y2 - y1, fill=False, lw=1.5,
                                  ls=self.STYLES[status], ec=color)
        self.artists.append(ax.add_patch(rect))
        if label:
            self.artists.append(ax.text(x1 - 0.5, y1 - 1.5, label, color=color, fontsize=8,
                                        va='bottom'))

    def close(self):
        self.plt.close(self.fig)


def evaluate_video(model: Path, video: Path, frames, index, gt: dict, out_dir: Path) -> dict:
    """Counts of the model output, saves error frames to out_dir."""
    empty = np.zeros((0, 4))
    conf0 = decoder_conf(model)
    writer = None
    tp = fp = fn = n_gt = n_err = n_frames = 0
    for k, det, net_input, mask, rejected in iter_pipeline(model, frames, index):
        n_frames += 1
        boxes = gt.get(k, empty)
        det_status, gt_status, t, f, n = match(det, boxes)
        tp, fp, fn = tp + t, fp + f, fn + n
        n_gt += len(boxes)
        if f or n:
            n_err += 1
            if SAVE_ERROR_FRAMES:
                if writer is None:
                    writer = ErrorFrameWriter(input_channels(model), net_input.shape[:2],
                                              decoder_grid(model))
                name = f'frame_{k:05d}.png'
                paths = ([out_dir / 'false_alarm' / name] if f else []) + \
                        ([out_dir / 'missed' / name] if n else [])
                writer.save(paths, net_input, mask,
                            f'{model_label(model.name, conf0)} | {video.stem} | frame {k} | '
                            f'FP {f}  FN {n}',
                            det, det_status, boxes, gt_status, rejected)
    if writer is not None:
        writer.close()
    return {'frames': n_frames, 'gt_boxes': n_gt, 'tp': tp, 'fp': fp, 'fn': fn,
            'error_frames': n_err}


def evaluate_model(model: Path, folders: dict):
    """Table rows of one model: per video and all videos of each folder."""
    rows = []
    conf = decoder_conf(model)
    for folder, videos in folders.items():
        total = None
        for video in videos:
            print(f'{model.name} / {video.relative_to(DATA_DIR)}', flush=True)
            frames, index = load_video(video)
            res = evaluate_video(model, video, frames, index, load_gt(video.with_suffix('.json')),
                                 OUT_DIR / folder / 'FailedImages' / model.name / video.stem)
            rows.append({'folder': folder.as_posix(), 'video': video.stem, 'model': model.name,
                         'conf': conf, **res, **scores(res['tp'], res['fp'], res['fn'])})
            total = res if total is None else {k: total[k] + v for k, v in res.items()}
        rows.append({'folder': folder.as_posix(), 'video': 'all videos', 'model': model.name,
                     'conf': conf, **total, **scores(total['tp'], total['fp'], total['fn'])})
    return rows


def plot_scores(table: pd.DataFrame, path: Path, title: str):
    """Precision / recall / F1 bars, one panel per model, a group per video."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parts = [('precision', '#2a78d6'), ('recall', '#1f9e4a'), ('f1', '#7a4fc9')]
    models = list(dict.fromkeys(table['model']))
    n_videos = table['video'].nunique()
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 1.0 * n_videos * len(models) + 1.8),
                             sharex=True, squeeze=False)
    h = 0.27
    for ax, model in zip(axes[:, 0], models):
        sub = table[table['model'] == model].iloc[::-1]
        y = np.arange(len(sub))
        for i, (col, color) in enumerate(parts):
            values = 100 * sub[col].to_numpy(float)
            yy = y + (1 - i) * h
            ax.barh(yy, np.nan_to_num(values), height=h, color=color, label=col)
            for yv, v in zip(yy, values):
                ax.text(min(np.nan_to_num(v), 100) + 0.5, yv, '-' if np.isnan(v) else f'{v:.1f}',
                        va='center', fontsize=7)
        ax.set_yticks(y, [f'{v} ({n} frames)' for v, n in zip(sub['video'], sub['frames'])],
                      fontsize=9)
        ax.set_title(model_label(model, sub['conf'].iloc[0]), loc='left', fontsize=11)
        ax.set_xlim(0, 105)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
    axes[-1, 0].set_xlabel('%')
    axes[0, 0].legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.15), frameon=False)
    fig.suptitle(f'{title}: GT evaluation, IoU {IOU_THRESHOLD:g}', x=0.01, ha='left',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pr(table: pd.DataFrame, path: Path, title: str):
    """Precision and recall of each model at its conf_threshold, all videos pooled."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    for _, r in table[table['video'] == 'all videos'].iterrows():
        ax.scatter(r['recall'], r['precision'], s=50, label=model_label(r['model'], r['conf']))
    ax.margins(0.08)
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set_title(f'{title}: all videos, IoU {IOU_THRESHOLD:g}', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    folders = find_videos()
    models = list_models()
    for folder in folders:
        shutil.rmtree(OUT_DIR / folder / 'FailedImages', ignore_errors=True)
    results = map_models(partial(evaluate_model, folders=folders), models)
    table = pd.DataFrame([r for model_rows in results for r in model_rows])
    for folder in folders:
        out = OUT_DIR / folder
        out.mkdir(parents=True, exist_ok=True)
        sub = table[table['folder'] == folder.as_posix()].drop(columns='folder')
        title = folder.as_posix() if folder.parts else DATA_DIR.name
        sub.to_csv(out / f'{OUT_STEM}.csv', index=False)
        plot_scores(sub, out / f'{OUT_STEM}_scores.png', title)
        plot_pr(sub, out / f'{OUT_STEM}_pr.png', title)
        with pd.option_context('display.width', 200, 'display.max_rows', None):
            print(f'\n{title}\n' + sub.round(3).to_string(index=False))
        print(f'Saved CSV, charts and error frames in {out}')


if __name__ == '__main__':
    main()
