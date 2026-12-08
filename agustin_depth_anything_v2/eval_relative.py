import csv
import sys
from pathlib import Path

import numpy as np

from dataset import KITTI_IMAGES, NYU_TEST_IDX, load_kitti, load_nyu
from model import load_model

RESULTS_DIR = Path(__file__).resolve().parent / 'resultados'
SEED = 0
MODELS = ['vits', 'vitb', 'midas']
NAMES = {'vits': 'DA-V2 Small', 'vitb': 'DA-V2 Base', 'midas': 'MiDaS v3.1 BEiT-L-512'}
# dataset -> (loader, number of images, max depth in meters)
DATASETS = {
    'nyu': (load_nyu, len(NYU_TEST_IDX), 10),
    'kitti': (load_kitti, len(KITTI_IMAGES), 80),
}
# Table 2 of the paper: model -> dataset -> (AbsRel, delta1)
PAPER = {
    'vits': {'nyu': (0.053, 0.973), 'kitti': (0.078, 0.936)},
    'vitb': {'nyu': (0.049, 0.976), 'kitti': (0.078, 0.939)},
    'midas': {'nyu': (0.048, 0.980), 'kitti': (0.127, 0.850)},
}


def align(pred, depth_gt, valid, max_depth):
    """Relative disparity -> depth in meters for the whole image, with scale and shift fitted on the valid pixels."""
    pred = pred.astype(np.float64)
    # Least squares fit of scale s and shift t in disparity space: s * pred + t ~ 1 / gt
    A = np.stack([pred[valid], np.ones(valid.sum())], axis=1)
    s, t = np.linalg.lstsq(A, 1 / depth_gt[valid].astype(np.float64), rcond=None)[0]
    # Aligned disparity >= 1 / max_depth (depth never beyond max_depth, no zero/negative disparity), then to depth
    return 1 / np.maximum(s * pred + t, 1 / max_depth)


def evaluate(pred, depth_gt, valid, max_depth):
    depth, gt = align(pred, depth_gt, valid, max_depth)[valid], depth_gt[valid].astype(np.float64)
    abs_rel = np.mean(np.abs(depth - gt) / gt)
    delta1 = np.mean(np.maximum(depth / gt, gt / depth) < 1.25)
    return abs_rel, delta1


def main(n):
    models = {name: load_model(name) for name in MODELS}
    rows = []
    for dataset, (load, size, max_depth) in DATASETS.items():
        # Fixed seed -> same subset on every run; every model is evaluated on the same images
        for idx in np.random.default_rng(SEED).choice(size, n, replace=False):
            image, depth_gt, valid = load(idx)
            for name, model in models.items():
                rows.append((name, dataset, idx, *evaluate(model.infer_image(image), depth_gt, valid, max_depth)))

    with open(RESULTS_DIR / f'relative_n{n}_seed{SEED}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'dataset', 'idx', 'abs_rel', 'delta1'])
        writer.writerows(rows)

    table = [
        r'\begin{tabular}{lcccc}',
        r'\hline',
        r'Modelo & NYU AbsRel $\downarrow$ & NYU $\delta_1$ $\uparrow$ & KITTI AbsRel $\downarrow$ & KITTI $\delta_1$ $\uparrow$ \\',
        r'\hline',
    ]
    for name in MODELS:
        cells = []
        for dataset in DATASETS:
            metrics = np.array([row[3:] for row in rows if row[0] == name and row[1] == dataset]).mean(axis=0)
            print(f'{name:5s} {dataset:5s} AbsRel={metrics[0]:.3f} delta1={metrics[1]:.3f}')
            # Each cell: ours (paper)
            cells += [f'{ours:.3f} ({paper:.3f})' for ours, paper in zip(metrics, PAPER[name][dataset])]
        table.append(f'{NAMES[name]} & ' + ' & '.join(cells) + r' \\')
    table += [r'\hline', r'\end{tabular}']
    (RESULTS_DIR / f'relative_n{n}_seed{SEED}.tex').write_text('\n'.join(table) + '\n')


if __name__ == '__main__':
    main(int(sys.argv[1]))
