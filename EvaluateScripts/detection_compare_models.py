# -*- coding: utf-8 -*-
"""
Runs each model's inference chain on test videos with one person per frame
and counts the detections per frame (exactly 1 / none / 2 or more) at the
conf_threshold of each model's JSON. Writes a CSV, a bar chart and pies of
all videos.

    python EvaluateScripts/detection_compare_models.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from eval_common import (HERE, decoder_conf, list_models, load_video, map_models, model_label,
                         run_pipeline)

VIDEO_DIR = HERE / 'dataOnePerson'
VIDEO_GLOB = '*_bg.h5'     # one person in every frame
N_BACKGROUND = 30          # first frames show only the background, not evaluated
OUT_CSV = HERE / 'DetectionResults' / 'detection_compare_models.csv'   # charts: <stem>.png, <stem>_all_videos.png


def summarize(counts: np.ndarray, max_conf: np.ndarray) -> dict:
    return {'frames': len(counts),
            'one_%': 100 * (counts == 1).mean(),
            'none_%': 100 * (counts == 0).mean(),
            'multi_%': 100 * (counts >= 2).mean(),
            'mean_max_conf': max_conf.mean()}


PARTS = [('one_%', 'exactly 1', '#1f9e4a'), ('none_%', 'none (missed)', '#d63b3b'),
         ('multi_%', '2 or more', '#2a78d6')]


def plot_pies(table: pd.DataFrame, path: Path):
    """Pie per model, all videos pooled."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    table = table[table['video'] == 'all videos']
    fig, axes = plt.subplots(1, len(table), squeeze=False, figsize=(3.2 * len(table), 4.8))
    for ax, (_, r) in zip(axes[0], table.iterrows()):
        ax.pie([r[col] for col, _, _ in PARTS], colors=[c for _, _, c in PARTS],
               startangle=90, counterclock=False,
               wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
               autopct=lambda p: f'{p:.0f}%' if p >= 5 else '',
               textprops={'color': 'white', 'fontsize': 10})
        ax.set_title(f"{r['model']}\nconf {r['conf']:g}, {int(r['frames'])} frames", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PARTS]
    fig.legend(handles, [n for _, n, _ in PARTS], ncol=3, loc='upper center',
               bbox_to_anchor=(0.5, 0.94), frameon=False)
    fig.suptitle('All videos: detections per frame', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot(table: pd.DataFrame, path: Path):
    """Stacked bars (1 / none / 2+), one panel per model, a bar per video."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(table['model']))
    n_videos = table['video'].nunique()
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 0.42 * n_videos * len(models) + 1.8),
                             sharex=True, squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        sub = table[table['model'] == model].iloc[::-1]
        labels = [f'{v} ({n} frames)' for v, n in zip(sub['video'], sub['frames'])]
        left = np.zeros(len(sub))
        for col, name, color in PARTS:
            values = sub[col].to_numpy()
            ax.barh(labels, values, left=left, color=color, edgecolor='white', label=name)
            for y, (x0, v) in enumerate(zip(left, values)):
                if v >= 8:
                    ax.text(x0 + v / 2, y, f'{v:.0f}%', ha='center', va='center',
                            color='white', fontsize=8)
            left += values
        ax.set_title(model_label(model, sub['conf'].iloc[0]), loc='left', fontsize=11)
        ax.set_xlim(0, 100)
        ax.tick_params(axis='y', labelsize=9)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
    axes[-1, 0].set_xlabel('share of frames (%)')
    axes[0, 0].legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.15), frameon=False)
    fig.suptitle('Detections per frame (one person in every frame)', x=0.01, ha='left',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_model(model: Path) -> list:
    """Table rows of one model: per video and all videos pooled."""
    rows, all_counts, all_max = [], [], []
    conf = decoder_conf(model)
    for video in sorted(VIDEO_DIR.glob(VIDEO_GLOB)):
        print(f'{model.name} / {video.name}', flush=True)
        frames, index = load_video(video)
        dets = [d for k, d in run_pipeline(model, frames, index).items() if k >= N_BACKGROUND]
        counts = np.array([len(d) for d in dets])
        max_conf = np.array([d[:, 4].max() if len(d) else 0.0 for d in dets])
        all_counts.append(counts)
        all_max.append(max_conf)
        rows.append({'video': video.name.split('_')[0], 'model': model.name, 'conf': conf,
                     **summarize(counts, max_conf)})
    # All videos pooled (frame-weighted average)
    return rows + [{'video': 'all videos', 'model': model.name, 'conf': conf,
                    **summarize(np.concatenate(all_counts), np.concatenate(all_max))}]


def main():
    rows = [r for model_rows in map_models(evaluate_model, list_models()) for r in model_rows]
    table = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(exist_ok=True)
    table.to_csv(OUT_CSV, index=False)
    png = OUT_CSV.with_suffix('.png')
    plot(table, png)
    print(f'Saved {png}')
    png = OUT_CSV.with_name(f'{OUT_CSV.stem}_all_videos.png')
    plot_pies(table, png)
    print(f'Saved {png}')
    with pd.option_context('display.width', 200, 'display.max_rows', None):
        print(table.round(2).to_string(index=False))
    print(f'Saved {OUT_CSV}')


if __name__ == '__main__':
    main()
