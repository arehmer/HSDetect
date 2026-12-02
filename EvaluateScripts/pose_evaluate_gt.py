# -*- coding: utf-8 -*-
"""
Evaluates each pose classifier (lying / not lying) on the ground-truth boxes,
independent of a detector. Every model is a folder in MODEL_DIR with its
engine parameter file (e.g. pose_engine_params.json of a PoseClassifier
training) and the files it references. Every video in DATA_DIR needs a
<stem>.json annotation file with the column 'pose'; boxes with a pose in
IGNORED_POSES are skipped.

Writes a CSV (per model and video, and all videos pooled), a bar chart and,
per model and video, up to MAX_ERROR_IMAGES random false alarms (not lying
called lying) and misses (lying not found) as images
(FailedImages/<model>/<video>/false_alarm, .../missed).

    python EvaluateScripts/pose_evaluate_gt.py
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from hsdetect import build_engine
from hsdetect.engine_io import find_engine_params_file, load_engine_params

from eval_common import HERE, load_video

MODEL_DIR = HERE / 'ClassifierModels'
DATA_DIR = HERE / 'data'
LYING = ('lying',)
IGNORED_POSES = ('undefined',)
MAX_ERROR_IMAGES = 20      # per model, video and kind, 0: none
SEED = 0
OUT_DIR = HERE / 'ClassifierResults'   # <stem>.csv, <stem>_scores.png, FailedImages/
OUT_STEM = 'pose_evaluate_gt'


def find_videos() -> list:
    """Videos with annotation files; exits if any annotation is missing."""
    videos = sorted(DATA_DIR.glob('*.h5'))
    if not videos:
        raise SystemExit(f'No videos in {DATA_DIR}')
    missing = [v.name for v in videos if not v.with_suffix('.json').exists()]
    if missing:
        raise SystemExit('Missing annotations (<video>.json) for:\n  ' + '\n  '.join(missing))
    return videos


def list_models() -> list:
    """(folder, engine) of every model in MODEL_DIR; exits if one does not build."""
    folders = sorted(p for p in MODEL_DIR.iterdir() if p.is_dir()) if MODEL_DIR.is_dir() else []
    if not folders:
        raise SystemExit(f'No models in {MODEL_DIR}')
    models, errors = [], []
    for folder in folders:
        try:
            models.append((folder, build_engine(**load_engine_params(
                find_engine_params_file(folder)))))
        except Exception as e:
            errors.append(f'{folder.name}: {type(e).__name__}: {e}')
    if errors:
        raise SystemExit('Models that do not build:\n  ' + '\n  '.join(errors))
    return models


def load_gt(path: Path) -> dict:
    """{frame_index: DataFrame of the person boxes with a known pose}."""
    df = pd.read_json(path, orient='table')
    df = df[(df['label'] == 'person') & ~df['pose'].isin(IGNORED_POSES)]
    return {int(k): g.reset_index(drop=True) for k, g in df.groupby('frame_index')}


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve (ties count half), NaN without both classes."""
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(scores).rank().to_numpy()
    return (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def scores(prob: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    """Metrics of the classified boxes (prob not NaN)."""
    ok = ~np.isnan(prob)
    prob, y = prob[ok], y[ok]
    pred = prob >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    return {'boxes': len(y), 'lying': int(y.sum()), 'not_classified': int((~ok).sum()),
            'accuracy': (tp + tn) / len(y) if len(y) else np.nan,
            'precision': p, 'recall': r,
            'f1': 2 * p * r / (p + r) if p + r else np.nan,
            'auc': auc(prob, y), 'fp': fp, 'fn': fn}


def save_error_image(path: Path, frame, box, window, patch, title: str):
    """Raw frame with the box (green) and the window (cyan) next to the patch."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    xtl, ytl, xbr, ybr = box
    wx, wy, s = window
    fig, (ax_frame, ax_patch) = plt.subplots(1, 2, figsize=(10, 4.2),
                                             gridspec_kw={'width_ratios': [4, 3]})
    ax_frame.imshow(frame, cmap='inferno', interpolation='nearest')
    ax_frame.add_patch(Rectangle((xtl - 0.5, ytl - 0.5), xbr - xtl, ybr - ytl,
                                 fill=False, edgecolor='lime', linewidth=1.5))
    ax_frame.add_patch(Rectangle((wx - 0.5, wy - 0.5), s, s, fill=False,
                                 edgecolor='cyan', linewidth=1.2, linestyle='--'))
    im = ax_patch.imshow(patch, cmap='inferno', interpolation='nearest')
    ax_patch.set_title('classifier input')
    fig.colorbar(im, ax=ax_patch, fraction=0.046)
    for ax in (ax_frame, ax_patch):
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def evaluate_video(name: str, engine, video: Path, rng) -> tuple:
    """(prob, y) of all boxes of the video; saves error images."""
    frames, index = load_video(video)
    gt = load_gt(video.with_suffix('.json'))
    probs, ys, refs = [], [], []
    for frame, k in zip(frames, index):
        boxes = gt.get(int(k))
        if boxes is None:
            continue
        prob, _ = engine.probabilities(frame, boxes)
        probs.append(prob)
        ys.append(boxes['pose'].isin(LYING).to_numpy())
        refs += [(frame, int(k), boxes.iloc[i]) for i in range(len(boxes))]
    if not probs:
        return np.zeros(0), np.zeros(0, bool)
    prob, y = np.concatenate(probs), np.concatenate(ys)

    if MAX_ERROR_IMAGES:
        out_dir = OUT_DIR / 'FailedImages' / name / video.stem
        pred = prob >= engine.threshold
        ok = ~np.isnan(prob)
        for kind, mask in (('false_alarm', ok & pred & ~y), ('missed', ok & ~pred & y)):
            idx = np.flatnonzero(mask)
            for i in np.sort(rng.choice(idx, min(MAX_ERROR_IMAGES, len(idx)), replace=False)):
                frame, k, row = refs[i]
                box = row[['xtl', 'ytl', 'xbr', 'ybr']].to_numpy(np.float64)
                window = engine.window(box, *frame.shape[:2])
                patch, _ = engine.patches(frame, row.to_frame().T)
                save_error_image(out_dir / kind / f'frame_{k:05d}_{i}.png', frame, box,
                                 window, patch[0, ..., 0],
                                 f'{name} | {video.stem} | frame {k} | pose {row["pose"]} | '
                                 f'P(lying) {prob[i]:.2f} (threshold {engine.threshold:g})')
    return prob, y


def evaluate_model(folder: Path, engine, videos: list) -> list:
    """Table rows of one model: per video and all videos pooled."""
    rng = np.random.default_rng(SEED)
    rows, all_prob, all_y = [], [], []
    for video in videos:
        print(f'{folder.name} / {video.name}', flush=True)
        prob, y = evaluate_video(folder.name, engine, video, rng)
        rows.append({'video': video.stem, 'model': folder.name,
                     **scores(prob, y, engine.threshold)})
        all_prob.append(prob)
        all_y.append(y)
    rows.append({'video': 'all videos', 'model': folder.name,
                 **scores(np.concatenate(all_prob), np.concatenate(all_y), engine.threshold)})
    return rows


def plot_scores(table: pd.DataFrame, path: Path):
    """Accuracy / precision / recall / AUC bars, one panel per model, a group per video."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parts = [('accuracy', '#7a4fc9'), ('precision', '#2a78d6'), ('recall', '#1f9e4a'),
             ('auc', '#d68a1f')]
    models = list(dict.fromkeys(table['model']))
    n_videos = table['video'].nunique()
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 1.2 * n_videos * len(models) + 1.8),
                             sharex=True, squeeze=False)
    h = 0.2
    for ax, model in zip(axes[:, 0], models):
        sub = table[table['model'] == model].iloc[::-1]
        y = np.arange(len(sub))
        for i, (col, color) in enumerate(parts):
            values = 100 * sub[col].to_numpy(float)
            yy = y + (1.5 - i) * h
            ax.barh(yy, np.nan_to_num(values), height=h, color=color, label=col)
            for yv, v in zip(yy, values):
                ax.text(min(np.nan_to_num(v), 100) + 0.5, yv, '-' if np.isnan(v) else f'{v:.1f}',
                        va='center', fontsize=7)
        ax.set_yticks(y, [f'{v} ({n} boxes, {l} lying)' for v, n, l in
                          zip(sub['video'], sub['boxes'], sub['lying'])], fontsize=9)
        ax.set_title(model, loc='left', fontsize=11)
        ax.set_xlim(0, 105)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
    axes[-1, 0].set_xlabel('%')
    axes[0, 0].legend(ncol=4, loc='lower left', bbox_to_anchor=(0, 1.15), frameon=False)
    fig.suptitle('Pose on GT boxes (lying / not lying)', x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    videos = find_videos()
    models = list_models()
    shutil.rmtree(OUT_DIR / 'FailedImages', ignore_errors=True)
    OUT_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame([r for folder, engine in models
                          for r in evaluate_model(folder, engine, videos)])
    csv = OUT_DIR / f'{OUT_STEM}.csv'
    table.to_csv(csv, index=False)
    plot_scores(table, OUT_DIR / f'{OUT_STEM}_scores.png')
    with pd.option_context('display.width', 200, 'display.max_rows', None):
        print(table.round(3).to_string(index=False))
    print(f'Saved {csv}, chart and error images in {OUT_DIR}')


if __name__ == '__main__':
    main()
