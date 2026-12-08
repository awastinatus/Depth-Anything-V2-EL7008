import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Must be imported first: train_kitti puts metric_depth/ in sys.path[0], so the imports below
# resolve to the metric copy of the model and to metric_depth/util
from train_kitti import KITTI, ROOT, SPLITS_DIR
from depth_anything_v2.dpt import DepthAnythingV2
from util.metric import eval_depth

RESULTS_DIR = ROOT / 'agustin_depth_anything_v2' / 'resultados'
MIN_DEPTH, MAX_DEPTH = 0.001, 80
# GT distance ranges in meters; the last one ends at MAX_DEPTH (valid mask)
RANGES = [(0, 10), (10, 20), (20, 50), (50, np.inf)]
RANGE_NAMES = ['0-10 m', '10-20 m', '20-50 m', '>50 m']
# Display name of each checkpoint id (<folder>_<file>)
NAMES = {
    'checkpoints_latest': 'Propio (KITTI real)',
    'checkpoints_depth_anything_v2_metric_vkitti_vits': 'Oficial (Virtual KITTI 2)',
}
COLORS = ['#257de0', '#f47230']
# Reference only, not comparable 1:1: Table 4b of the paper (ViT-S fine-tuned on KITTI), trained on all of
# KITTI and evaluated on another split
PAPER_ROW = r'Paper, Tabla 4b (ViT-S, todo KITTI; otro split)$^*$ & 0.053 & 2.235 & 0.973'


def checkpoint_id(checkpoint_path):
    return f'{checkpoint_path.parent.name}_{checkpoint_path.stem}'


@torch.no_grad()
def evaluate(checkpoint_path):
    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=MAX_DEPTH)
    state = torch.load(checkpoint_path, map_location='cpu')
    # My checkpoints keep the weights under 'model' (with optimizer and epoch); the official one is a plain state_dict
    model.load_state_dict(state['model'] if 'model' in state else state)
    model.cuda().eval()

    # Val mode: only the image is resized (to 518 x ~1792); the GT keeps its original 352 x 1216
    # num_workers=0: worker processes would re-import this script without my folder in sys.path
    # (train_kitti replaced it with metric_depth/), so 'import train_kitti' fails in them
    valloader = DataLoader(KITTI(SPLITS_DIR / 'val.txt', 'val'), batch_size=1, num_workers=0)

    rows = []
    # Per range, sums over the valid pixels of all images: [n pixels, sum abs rel, sum squared error, n with delta < 1.25]
    sums = np.zeros((len(RANGES), 4))
    for sample in valloader:
        depth = sample['depth'].cuda()[0]
        pred = model(sample['image'].cuda())
        # Metric prediction back to the GT size, same as the validation loop of train_kitti.py
        pred = F.interpolate(pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]
        valid = sample['valid_mask'].cuda()[0] & (depth >= MIN_DEPTH) & (depth <= MAX_DEPTH)
        # Meters vs meters directly: no scale/shift alignment
        rows.append({'image': sample['image_path'][0], **eval_depth(pred[valid], depth[valid])})

        p, g = pred[valid], depth[valid]
        for i, (lo, hi) in enumerate(RANGES):
            m = (g >= lo) & (g < hi)
            sums[i] += [m.sum().item(), (torch.abs(p - g) / g)[m].sum().item(), ((p - g) ** 2)[m].sum().item(),
                        (torch.max(p / g, g / p) < 1.25)[m].sum().item()]

    out = RESULTS_DIR / f'metric_{checkpoint_id(checkpoint_path)}.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Overall metrics: mean over images (same as the validation loop and the paper)
    mean = {k: np.mean([row[k] for row in rows]) for k in ['abs_rel', 'rmse', 'd1']}
    print(f'{len(rows)} images -> {out.relative_to(ROOT)}')
    for k, v in mean.items():
        print(f'{k:8s} {v:.3f}')

    # Ranges: pooled pixels (not per-image means), since many images have no pixels in some ranges
    n = sums[:, 0]
    return mean, {'pixels': n, 'abs_rel': sums[:, 1] / n, 'rmse': np.sqrt(sums[:, 2] / n), 'd1': sums[:, 3] / n}


def main(checkpoint_paths):
    checkpoint_paths = [Path(p) for p in checkpoint_paths]
    evaluations = {checkpoint_id(p): evaluate(p) for p in checkpoint_paths}
    means = {cid: e[0] for cid, e in evaluations.items()}
    results = {cid: e[1] for cid, e in evaluations.items()}

    # Overall comparison + paper reference row
    table = [r'\begin{tabular}{lccc}', r'\hline',
             r'Modelo & AbsRel $\downarrow$ & RMSE (m) $\downarrow$ & $\delta_1$ $\uparrow$ \\', r'\hline']
    for cid, m in means.items():
        table.append(f'{NAMES.get(cid, cid)} & {m["abs_rel"]:.3f} & {m["rmse"]:.3f} & {m["d1"]:.3f}' + r' \\')
    table += [r'\hline', PAPER_ROW + r' \\', r'\hline',
              r'\multicolumn{4}{l}{\footnotesize $^*$Entrenado con todo KITTI y evaluado en otro split: solo como referencia.} \\',
              r'\end{tabular}']
    (RESULTS_DIR / 'metric_comparison.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')

    table = [r'\begin{tabular}{llrccc}', r'\hline',
             r'Modelo & Rango & Píxeles & AbsRel $\downarrow$ & RMSE (m) $\downarrow$ & $\delta_1$ $\uparrow$ \\', r'\hline']
    for cid, r in results.items():
        for i, name in enumerate(RANGE_NAMES):
            print(f'{cid:50s} {name:8s} pixels={int(r["pixels"][i]):9d} abs_rel={r["abs_rel"][i]:.3f} '
                  f'rmse={r["rmse"][i]:.3f} d1={r["d1"][i]:.3f}')
            table.append(f'{NAMES.get(cid, cid)} & {name} & {int(r["pixels"][i])} & {r["abs_rel"][i]:.3f} & '
                         f'{r["rmse"][i]:.3f} & {r["d1"][i]:.3f}' + r' \\')
        table.append(r'\hline')
    table.append(r'\end{tabular}')
    (RESULTS_DIR / 'metric_ranges.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')

    # One panel per metric, grouped bars: ranges on x, one bar per model
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    width = 0.8 / len(results)
    x = np.arange(len(RANGES))
    for ax, (key, label) in zip(axes, [('abs_rel', 'AbsRel ↓'), ('rmse', 'RMSE (m) ↓'), ('d1', 'δ1 ↑')]):
        for j, (cid, r) in enumerate(results.items()):
            ax.bar(x + (j - (len(results) - 1) / 2) * width, r[key], width, color=COLORS[j], label=NAMES.get(cid, cid))
        ax.set_xticks(x, RANGE_NAMES)
        ax.set_xlabel('Distancia en el ground truth')
        ax.set_title(label)
        ax.grid(axis='y', alpha=0.3)
    axes[2].set_ylim(0, 1)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'metric_ranges.png', dpi=200)


if __name__ == '__main__':
    main(sys.argv[1:])
