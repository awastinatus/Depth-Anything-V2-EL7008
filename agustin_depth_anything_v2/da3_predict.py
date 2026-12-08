# Runs in the DA3 environment (DA3 pins numpy<2, which clashes with the main project):
#   DA3_LOG_LEVEL=WARN uv run --project agustin_depth_anything_v2/da3_env python agustin_depth_anything_v2/da3_predict.py
import csv

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from depth_anything_3.api import DepthAnything3

from dataset import KITTI_DIR, KITTI_IMAGES, ROOT
from eval_relative import DATASETS
from failure_cases import DA3_DIR, RESULTS_DIR, figure_images
# failure_cases -> model.py put Depth-Anything-V2/ in sys.path: same eval_depth as eval_metric.py
from metric_depth.util.metric import eval_depth

DA3_SCALE = 300  # DA3 README: metric depth = focal * output / 300
# NYU Depth v2 RGB camera intrinsics (NYU toolbox, camera_params.m)
NYU_K = np.array([[518.8579, 0, 325.5824], [0, 519.4696, 253.7362], [0, 0, 1]])
DA3_CSV = 'metric_da3metric_large.csv'  # same columns as the CSVs of eval_metric.py
# Task 2 comparison: display name -> per-image CSV
TABLE = {
    'Propio (DA-V2 Small, KITTI real)': 'metric_checkpoints_latest.csv',
    'Oficial (DA-V2 Small, Virtual KITTI 2)': 'metric_checkpoints_depth_anything_v2_metric_vkitti_vits.csv',
    'DA3METRIC-LARGE': DA3_CSV,
}


def predict(model, image):
    """BGR uint8 in, DA3 raw (canonical) depth out, at DA3's processing resolution (longest side 504)."""
    # One image per call: a list of several images is treated as views of the same scene
    return model.inference([np.ascontiguousarray(image[..., ::-1])]).depth[0]  # DA3 expects RGB


def to_meters(depth, K, shape):
    # Focal in pixels of the processed image: DA3 resized the image, so fx and fy are scaled by the resize factor
    # of each axis and averaged (as apply_metric_scaling in Depth-Anything-3/src/depth_anything_3/utils/alignment.py)
    h, w = shape
    focal = (K[0, 0] * depth.shape[1] / w + K[1, 1] * depth.shape[0] / h) / 2
    return focal * depth / DA3_SCALE


def kitti_K(idx):
    return np.loadtxt(KITTI_DIR / 'intrinsics' / f'{KITTI_IMAGES[idx].stem}.txt').reshape(3, 3)


@torch.no_grad()
def main():
    model = DepthAnything3.from_pretrained('depth-anything/DA3METRIC-LARGE').to('cuda').eval()

    # Task 2 protocol on the 1000 KITTI validation images: meters vs meters, no alignment, same eval_depth
    rows = []
    for idx, path in enumerate(KITTI_IMAGES):
        image, depth_gt, valid = DATASETS['kitti'][0](idx)
        depth = to_meters(predict(model, image), kitti_K(idx), image.shape[:2])
        # Back to the GT size with the same interpolation as eval_metric.py
        pred = F.interpolate(torch.from_numpy(depth)[None, None], depth_gt.shape, mode='bilinear', align_corners=True)
        valid = torch.from_numpy(valid)
        rows.append({'image': path.relative_to(ROOT).as_posix(),
                     **eval_depth(pred[0, 0][valid], torch.from_numpy(depth_gt)[valid])})
    with open(RESULTS_DIR / DA3_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Comparison table: mean over images of each model's per-image CSV
    table = [r'\begin{tabular}{lccc}', r'\hline',
             r'Modelo & AbsRel $\downarrow$ & RMSE (m) $\downarrow$ & $\delta_1$ $\uparrow$ \\', r'\hline']
    for label, file in TABLE.items():
        with open(RESULTS_DIR / file) as f:
            csv_rows = list(csv.DictReader(f))
        metrics = [np.mean([float(row[k]) for row in csv_rows]) for k in ['abs_rel', 'rmse', 'd1']]
        print(f'{label:40s} AbsRel {metrics[0]:.3f}  RMSE {metrics[1]:.3f}  d1 {metrics[2]:.3f}')
        table.append(f'{label} & ' + ' & '.join(f'{m:.3f}' for m in metrics) + r' \\')
    table += [r'\hline', r'\end{tabular}']
    (RESULTS_DIR / 'da3_comparison.tex').write_text('\n'.join(table) + '\n')

    # Predictions of the failure-case images, read by failure_cases.py
    DA3_DIR.mkdir(exist_ok=True)
    for name, dataset, idx, _ in figure_images():
        if dataset is None:
            # Own photo: no intrinsics, so the raw (canonical) output is kept
            depth = predict(model, cv2.imread(str(idx)))
        else:
            image = DATASETS[dataset][0](idx)[0]
            depth = to_meters(predict(model, image), kitti_K(idx) if dataset == 'kitti' else NYU_K, image.shape[:2])
        np.save(DA3_DIR / f'{name}.npy', depth)


if __name__ == '__main__':
    main()
