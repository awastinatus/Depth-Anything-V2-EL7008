import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import KITTI_IMAGES, ROOT
from eval_relative import DATASETS, align
from model import DEVICE, MODEL_CONFIGS, load_model
# model.py put Depth-Anything-V2/ in sys.path, so metric_depth/ is importable as a (namespace) package: the metric
# copy of the model gets its own module name and does not clash with the relative copy (depth_anything_v2)
from metric_depth.depth_anything_v2.dpt import DepthAnythingV2 as MetricDepthAnythingV2

RESULTS_DIR = ROOT / 'agustin_depth_anything_v2' / 'resultados'
OUT_DIR = RESULTS_DIR / 'casos_falla'
# DA3METRIC-LARGE prediction of every figure image (DA3 processing resolution), written by da3_predict.py, which
# runs in its own environment: run it before this script
DA3_DIR = RESULTS_DIR / 'da3'
OWN_PHOTOS_DIR = ROOT / 'datasets' / 'casos_falla_propias'
METRIC_CHECKPOINT = ROOT / 'agustin_depth_anything_v2' / 'checkpoints' / 'latest.pth'
N_WORST = 10
ERROR_VMAX = 0.5  # top of the error colormap (per-pixel AbsRel); larger errors share the brightest color
# Hand-picked images with glass, sky and reflective surfaces. Index = position in the NYU test split / in
# val_selection_cropped (same as load_nyu / load_kitti). NYU candidates: test images with the largest fraction of
# 'mirror' (310, 299, 26) and 'window' (3, 138) pixels in the NYU labels, plus 136 (office with glass partition
# walls). KITTI: picked from the contact sheets of developer_kitti_thumbnails.py
CHOSEN = {'nyu': [310, 299, 26, 3, 138, 136], 'kitti': [29, 37, 289, 328, 442, 787]}


def figure_images():
    """(figure name, dataset, idx, DA-V2 model) of every figure; own photos have dataset None and the path as idx."""
    # 10 worst KITTI images of my metric model (per-image AbsRel from eval_metric.py)
    with open(RESULTS_DIR / 'metric_checkpoints_latest.csv') as f:
        worst = sorted(csv.DictReader(f), key=lambda row: float(row['abs_rel']), reverse=True)[:N_WORST]
    kitti_names = [path.name for path in KITTI_IMAGES]
    images = [(f'kitti_peor{rank:02d}_idx{idx}', 'kitti', idx, 'metric')
              for rank, idx in enumerate((kitti_names.index(Path(row['image']).name) for row in worst), 1)]

    # 10 worst NYU images of relative Small (per-image AbsRel from eval_relative.py)
    with open(RESULTS_DIR / 'relative_n200_seed0.csv') as f:
        rows = [row for row in csv.DictReader(f) if row['model'] == 'vits' and row['dataset'] == 'nyu']
    worst = sorted(rows, key=lambda row: float(row['abs_rel']), reverse=True)[:N_WORST]
    images += [(f'nyu_peor{rank:02d}_idx{row["idx"]}', 'nyu', int(row['idx']), 'relative')
               for rank, row in enumerate(worst, 1)]

    # Hand-picked NYU / KITTI images and own photos, with relative Small
    images += [(f'{dataset}_elegida_idx{idx}', dataset, idx, 'relative')
               for dataset, indices in CHOSEN.items() for idx in indices]
    images += [(f'propia_{path.stem}', None, path, 'relative') for path in sorted(OWN_PHOTOS_DIR.glob('*'))]
    return images


def save_figure(name, title, image, preds, depth_gt=None, valid=None):
    """One figure: RGB, GT (if any) and, for each (label, prediction), the prediction and its AbsRel error map."""
    panels = [('RGB', image[..., ::-1], None, None, None, None)]
    if depth_gt is None:
        # No GT: each model's output as inverse depth / disparity, with its own color scale
        panels += [(label, pred, 'Spectral_r', None, None, 'mayor = más cerca') for label, pred in preds]
    else:
        # Same depth color scale for GT and predictions; pixels without GT are left white (NaN)
        vmax = depth_gt[valid].max()
        panels.append(('Ground truth', np.where(valid, depth_gt, np.nan), 'Spectral', 0, vmax, 'profundidad (m)'))
        for label, pred in preds:
            error = np.where(valid, np.abs(pred - depth_gt) / np.where(valid, depth_gt, 1), np.nan)
            panels += [(f'{label} · AbsRel {np.nanmean(error):.3f}', pred, 'Spectral', 0, vmax, 'profundidad (m)'),
                       ('Error |pred - GT| / GT', error, 'inferno', 0, ERROR_VMAX, 'AbsRel por píxel')]

    # With GT: rows of (RGB, GT), (prediction, error), ...; without GT: one row
    h, w = image.shape[:2]
    cols = 2 if depth_gt is not None else len(panels)
    rows = -(-len(panels) // cols)
    panel_w = 9 if w > 2 * h else 4.5  # wide KITTI images get wider panels
    fig, axes = plt.subplots(rows, cols, figsize=(cols * panel_w * 1.25, rows * (panel_w * h / w + 0.6)),
                             layout='constrained', squeeze=False)
    for ax, (panel_title, data, cmap, vmin, vmax, label) in zip(axes.flat, panels):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        if label:
            fig.colorbar(im, ax=ax, label=label)
        ax.set_title(panel_title)
        ax.axis('off')
    fig.suptitle(title)
    fig.savefig(OUT_DIR / f'{name}.png', dpi=150)
    plt.close(fig)


@torch.no_grad()
def main():
    OUT_DIR.mkdir(exist_ok=True)
    relative = load_model('vits')
    metric = MetricDepthAnythingV2(**MODEL_CONFIGS['vits'], max_depth=DATASETS['kitti'][2])
    metric.load_state_dict(torch.load(METRIC_CHECKPOINT, map_location='cpu')['model'])
    metric = metric.to(DEVICE).eval()

    for name, dataset, idx, v2_model in figure_images():
        if dataset is None:
            # Own photo (no GT): relative disparity of DA-V2 and inverse of DA3's raw output (no K -> no meters)
            image, depth_gt, valid = cv2.imread(str(idx)), None, None
            title, v2_label, da3_label = idx.name, 'DA-V2 Small relativo', 'DA3METRIC-LARGE, 1 / salida (sin K)'
            v2_pred = relative.infer_image(image)
        else:
            load, _, max_depth = DATASETS[dataset]
            image, depth_gt, valid = load(idx)
            title, da3_label = f'{dataset.upper()} #{idx}', 'DA3METRIC-LARGE (métrico, sin alinear)'
            if v2_model == 'metric':
                # My metric model: meters directly
                v2_label, v2_pred = 'DA-V2 Small métrico propio', metric.infer_image(image)
            else:
                # Relative Small aligned to the GT (scale and shift), as in Part 1
                v2_label = 'DA-V2 Small relativo (alineado)'
                v2_pred = align(relative.infer_image(image), depth_gt, valid, max_depth)

        # DA3 prediction back to the original image size
        da3_pred = cv2.resize(np.load(DA3_DIR / f'{name}.npy'), image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        if dataset is None:
            da3_pred = 1 / da3_pred
        save_figure(name, title, image, [(v2_label, v2_pred), (da3_label, da3_pred)], depth_gt, valid)


if __name__ == '__main__':
    main()
