import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

ROOT = Path(__file__).resolve().parents[1]
# Metric copy of the model (head with Sigmoid * max_depth)
sys.path.insert(0, str(ROOT / 'Depth-Anything-V2' / 'metric_depth'))
from depth_anything_v2.dpt import DepthAnythingV2

VAL_DIR = ROOT / 'datasets' / 'kitti' / 'depth_selection' / 'val_selection_cropped'
VAL_IMAGES = sorted((VAL_DIR / 'image').glob('*.png'))
RESULTS_DIR = ROOT / 'agustin_depth_anything_v2' / 'resultados'
MAX_DEPTH = 80
BEV_IDX = 0  # image shown in the bird's-eye-view plot
CLASSES = {1: 'person', 2: 'bicycle', 3: 'car'}  # COCO label ids of the torchvision detector
SCORE_THRESHOLD = 0.5
MIN_LIDAR_POINTS = 50  # extra summary row: only boxes with a well-sampled LiDAR median
GROUP_NAMES = {'person': 'Personas', 'bicycle': 'Bicicletas', 'car': 'Autos', 'all': 'Todas',
               f'all, >= {MIN_LIDAR_POINTS} LiDAR': f'Todas, $\\geq$ {MIN_LIDAR_POINTS} puntos LiDAR'}
# Object distance ranges (LiDAR median of the box) and display names, same as eval_metric.py
# (not imported from there: eval_metric -> train_kitti would make 'dataset' resolve to my dataset.py here)
RANGES = [(0, 10), (10, 20), (20, 50), (50, np.inf)]
RANGE_NAMES = ['0-10 m', '10-20 m', '20-50 m', '>50 m']
NAMES = {
    'checkpoints_latest': 'Propio (KITTI real)',
    'checkpoints_depth_anything_v2_metric_vkitti_vits': 'Oficial (Virtual KITTI 2)',
}
COLORS = ['#257de0', '#f47230']


def depth_to_points(depth, K):
    # Back-projection with the pinhole model: pixel (u, v) at depth Z -> camera point (X, Y, Z)
    #   X = (u - cx) * Z / fx,  Y = (v - cy) * Z / fy
    # Camera frame: X right, Y down, Z forward (meters). Output keeps the image grid, [H, W, 3],
    # so point [v, u] still belongs to pixel (u, v)
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - K[0, 2]) * depth / K[0, 0]
    y = (v - K[1, 2]) * depth / K[1, 1]
    return np.stack([x, y, depth], axis=-1)


def load_val(idx):
    # Image (BGR), intrinsics K (3x3, already adjusted to the crop) and raw LiDAR depth (meters, 0 = no point)
    image_path = VAL_IMAGES[idx]
    image = cv2.imread(str(image_path))
    K = np.loadtxt(VAL_DIR / 'intrinsics' / f'{image_path.stem}.txt').reshape(3, 3)
    lidar_path = VAL_DIR / 'velodyne_raw' / image_path.name.replace('_sync_image_', '_sync_velodyne_raw_')
    lidar = cv2.imread(str(lidar_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
    return image, K, lidar


def lidar_error(depth, lidar, K):
    # 3D distance between the pseudo-LiDAR point and the real LiDAR point of the same pixel,
    # only on pixels with a LiDAR point within the model range (0, MAX_DEPTH]
    valid = (lidar > 0) & (lidar <= MAX_DEPTH)
    return np.linalg.norm(depth_to_points(depth, K)[valid] - depth_to_points(lidar, K)[valid], axis=1)


def box_distance(points, box):
    # Distance to the object = median Z of the cloud points inside the box (x1, y1, x2, y2 in pixels).
    # The median ignores the background pixels that also fall inside the box, as long as the object
    # covers most of it. Z = 0 means no point (sparse LiDAR cloud)
    x1, y1, x2, y2 = np.round(box).astype(int)
    z = points[y1:y2, x1:x2, 2]
    return np.median(z[z > 0])


def plot_bev(depth, lidar, K, path):
    # Bird's-eye view: X (lateral) vs Z (forward), height Y dropped
    pseudo = depth_to_points(depth, K).reshape(-1, 3)
    real = depth_to_points(lidar, K)[lidar > 0]
    plt.figure(figsize=(7, 8))
    plt.scatter(pseudo[:, 0], pseudo[:, 2], s=0.05, c='#257de0', label='pseudo-LiDAR (DA-V2 Small métrico)')
    plt.scatter(real[:, 0], real[:, 2], s=0.5, c='#f47230', label='LiDAR real (velodyne_raw)')
    plt.xlabel('X lateral (m)')
    plt.ylabel('Z frente al vehículo (m)')
    plt.xlim(-30, 30)
    plt.ylim(0, MAX_DEPTH)
    plt.gca().set_aspect('equal')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.07), markerscale=20)  # below the axes, off the data
    plt.title(VAL_IMAGES[BEV_IDX].name, fontsize=9)
    plt.savefig(path, dpi=200, bbox_inches='tight')


def evaluate(checkpoint_path, detector):
    cid = f'{checkpoint_path.parent.name}_{checkpoint_path.stem}'
    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=MAX_DEPTH)
    state = torch.load(checkpoint_path, map_location='cpu')
    # My checkpoints keep the weights under 'model' (with optimizer and epoch); the official one is a plain state_dict
    model.load_state_dict(state['model'] if 'model' in state else state)
    model.cuda().eval()

    rows, box_rows = [], []
    for idx, image_path in enumerate(VAL_IMAGES):
        image, K, lidar = load_val(idx)
        # infer_image: same resize to 518 + bilinear back to the original size as in eval_metric.py
        depth = model.infer_image(image)
        error = lidar_error(depth, lidar, K)
        rows.append((image_path.name, len(error), error.mean()))
        if idx == BEV_IDX:
            plot_bev(depth, lidar, K, RESULTS_DIR / f'pseudo_lidar_bev_{cid}.png')

        # Detector input: RGB float tensor [3, H, W] in [0, 1]
        with torch.no_grad():
            detections = detector([torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).float().div(255).cuda()])[0]
        pseudo = depth_to_points(depth, K)
        real = depth_to_points(np.where(lidar <= MAX_DEPTH, lidar, 0), K)  # same LiDAR range as lidar_error
        for box, label, score in zip(*(detections[k].cpu().numpy() for k in ['boxes', 'labels', 'scores'])):
            if label not in CLASSES or score < SCORE_THRESHOLD:
                continue
            x1, y1, x2, y2 = np.round(box).astype(int)
            n_lidar = (real[y1:y2, x1:x2, 2] > 0).sum()
            if n_lidar == 0:  # no LiDAR reference for this box
                continue
            box_rows.append((image_path.name, CLASSES[label], score, x1, y1, x2, y2, n_lidar,
                             box_distance(pseudo, box), box_distance(real, box)))

    with open(RESULTS_DIR / f'pseudo_lidar_error_{cid}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'n_points', 'mean_3d_error'])
        writer.writerows(rows)

    with open(RESULTS_DIR / f'pseudo_lidar_boxes_{cid}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'class', 'score', 'x1', 'y1', 'x2', 'y2', 'n_lidar', 'pseudo_distance', 'lidar_distance'])
        writer.writerows(box_rows)

    mean_3d_error = np.mean([row[2] for row in rows])
    print(cid)
    print(f'mean 3D error over {len(rows)} images: {mean_3d_error:.3f} m')
    # Object distance summary per class, all boxes, and all boxes with >= MIN_LIDAR_POINTS LiDAR points
    groups = [(name, [row for row in box_rows if row[1] == name]) for name in CLASSES.values()]
    groups += [('all', box_rows), (f'all, >= {MIN_LIDAR_POINTS} LiDAR', [row for row in box_rows if row[7] >= MIN_LIDAR_POINTS])]
    summary = []
    for name, group in groups:
        pred, real = np.array([row[8:] for row in group]).T
        rel = np.abs(pred - real) / real
        summary.append((name, len(group), np.mean(np.abs(pred - real)), rel.mean(), np.median(rel)))
        print(f'{name:20s} boxes={len(group):5d}  abs error={summary[-1][2]:.2f} m  '
              f'abs rel={summary[-1][3]:.3f}  median abs rel={summary[-1][4]:.3f}')

    # Objects grouped by their LiDAR distance
    pred, real = np.array([row[8:] for row in box_rows]).T
    result = {'boxes': [], 'abs_error': [], 'abs_rel': [], 'median_abs_rel': []}
    for lo, hi in RANGES:
        m = (real >= lo) & (real < hi)
        rel = np.abs(pred[m] - real[m]) / real[m]
        result['boxes'].append(m.sum())
        result['abs_error'].append(np.mean(np.abs(pred[m] - real[m])))
        result['abs_rel'].append(rel.mean())
        result['median_abs_rel'].append(np.median(rel))
    return cid, mean_3d_error, summary, result


def main(checkpoint_paths):
    # Faster R-CNN pretrained on COCO (box mAP 46.7), only used for its boxes
    detector = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT).cuda().eval()
    evaluations = [evaluate(Path(p), detector) for p in checkpoint_paths]
    results = {cid: result for cid, _, _, result in evaluations}

    # Summary: mean 3D error vs LiDAR (task 6) and object distance error per class (task 7)
    table = [r'\begin{tabular}{llrccc}', r'\hline',
             r'Modelo & Objetos & Cajas & Error abs. (m) $\downarrow$ & AbsRel $\downarrow$ & AbsRel mediano $\downarrow$ \\',
             r'\hline']
    for cid, mean_3d_error, summary, _ in evaluations:
        table.append(f'{NAMES.get(cid, cid)} & \\multicolumn{{5}}{{l}}{{Error 3D medio vs. LiDAR: {mean_3d_error:.3f} m}}' + r' \\')
        for name, n, abs_error, abs_rel, median_abs_rel in summary:
            table.append(f' & {GROUP_NAMES.get(name, name)} & {n} & {abs_error:.2f} & {abs_rel:.3f} & {median_abs_rel:.3f}' + r' \\')
        table.append(r'\hline')
    table.append(r'\end{tabular}')
    (RESULTS_DIR / 'pseudo_lidar_summary.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')

    table = [r'\begin{tabular}{llrccc}', r'\hline',
             r'Modelo & Rango (LiDAR) & Objetos & Error abs. (m) $\downarrow$ & AbsRel $\downarrow$ & AbsRel mediano $\downarrow$ \\',
             r'\hline']
    for cid, r in results.items():
        for i, name in enumerate(RANGE_NAMES):
            print(f'{cid:50s} {name:8s} boxes={r["boxes"][i]:5d} abs_error={r["abs_error"][i]:.2f} '
                  f'abs_rel={r["abs_rel"][i]:.3f} median_abs_rel={r["median_abs_rel"][i]:.3f}')
            table.append(f'{NAMES.get(cid, cid)} & {name} & {r["boxes"][i]} & {r["abs_error"][i]:.2f} & '
                         f'{r["abs_rel"][i]:.3f} & {r["median_abs_rel"][i]:.3f}' + r' \\')
        table.append(r'\hline')
    table.append(r'\end{tabular}')
    (RESULTS_DIR / 'pseudo_lidar_ranges.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')

    # One panel per metric, grouped bars: ranges on x, one bar per model
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    width = 0.8 / len(results)
    x = np.arange(len(RANGES))
    for ax, (key, label) in zip(axes, [('abs_error', 'Error absoluto (m) ↓'), ('abs_rel', 'AbsRel medio ↓'),
                                       ('median_abs_rel', 'AbsRel mediano ↓')]):
        for j, (cid, r) in enumerate(results.items()):
            ax.bar(x + (j - (len(results) - 1) / 2) * width, r[key], width, color=COLORS[j], label=NAMES.get(cid, cid))
        ax.set_xticks(x, RANGE_NAMES)
        ax.set_xlabel('Distancia del objeto en el LiDAR')
        ax.set_title(label)
        ax.grid(axis='y', alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'pseudo_lidar_ranges.png', dpi=200)


if __name__ == '__main__':
    main(sys.argv[1:])
