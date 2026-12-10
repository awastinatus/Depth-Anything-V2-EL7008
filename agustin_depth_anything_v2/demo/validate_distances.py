import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'agustin_depth_anything_v2'))
sys.path.insert(0, str(ROOT / 'Depth-Anything-V2' / 'metric_depth'))
from depth_anything_v2.dpt import DepthAnythingV2
from pseudo_lidar import box_distance, depth_to_points

# Same indoor model (Hypersim, max 20 m) that demo.py --model interior used for the captures
CHECKPOINT = ROOT / 'Depth-Anything-V2' / 'metric_depth' / 'checkpoints' / 'depth_anything_v2_metric_hypersim_vits.pth'
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
DEMO_DIR = ROOT / 'agustin_depth_anything_v2' / 'resultados' / 'demo'
CAMERA_DIR = Path(__file__).resolve().parent / 'camera'
INPUT_SIZES = [252, 364, 518]
NEAR = 1.5  # meters: splits the objects on the table (0.5-1.15 m) from those at the back of the room (2-2.8 m)
STYLE = {252: ('#257de0', 'o'), 364: ('#f47230', 's'), 518: ('#00b894', '^')}  # color and marker per input size


def main():
    # Boxes saved by demo.py (key s) and tape-measure distances written by hand for the same captures
    with open(DEMO_DIR / 'mediciones.csv') as f:
        boxes = {row['image']: [int(row[k]) for k in ('x1', 'y1', 'x2', 'y2')] for row in csv.DictReader(f)}
    with open(DEMO_DIR / 'distancias_reales.csv') as f:
        captures = list(csv.DictReader(f))

    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=20)
    model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu'))
    model = model.to(DEVICE).eval()

    # Each clean frame is re-run at every input size with the same box, so only the input size changes
    rows = []
    for capture in captures:
        frame = cv2.imread(str(DEMO_DIR / capture['image']))
        K = np.loadtxt(CAMERA_DIR / f'K_{capture["camera"]}.txt').reshape(3, 3)
        for size in INPUT_SIZES:
            depth = model.infer_image(frame, size)
            estimated = box_distance(depth_to_points(depth, K), boxes[capture['image']])
            rows.append({**capture, 'input_size': size, 'estimated_m': f'{estimated:.3f}'})
    with open(DEMO_DIR / 'validacion_distancias.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Summary per camera, light and input size: AbsRel and median estimated / real ratio (> 1 = overestimates),
    # for all objects and split into near and far
    groups = list(dict.fromkeys((row['camera'], row['light']) for row in rows))
    table = [r'\begin{tabular}{llrrccccc}', r'\hline',
             r'Cámara & Luz & Entrada & $n$ & AbsRel & AbsRel cerca & AbsRel lejos & Razón cerca & Razón lejos \\',
             r'\hline']
    for camera, light in groups:
        for size in INPUT_SIZES:
            group = [row for row in rows if (row['camera'], row['light'], row['input_size']) == (camera, light, size)]
            real = np.array([float(row['real_m']) for row in group])
            estimated = np.array([float(row['estimated_m']) for row in group])
            error, ratio, near = np.abs(estimated - real) / real, estimated / real, real < NEAR
            values = [error.mean(), error[near].mean(), error[~near].mean(), np.median(ratio[near]),
                      np.median(ratio[~near])]
            print(f'{camera:10s} {light or "-":8s} {size}  n={len(group):2d}  ' + '  '.join(f'{v:.2f}' for v in values))
            table.append(f'{camera.replace("_", " ")} & {light or "--"} & {size} & {len(group)} & '
                         + ' & '.join(f'{v:.2f}' for v in values) + r' \\')
        table.append(r'\hline')
    table.append(r'\end{tabular}')
    (DEMO_DIR / 'validacion_distancias.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')

    # Estimated vs real distance, one panel per camera and light; on the dashed line the estimate is exact
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 5), sharey=True)
    for ax, (camera, light) in zip(axes, groups):
        for i, size in enumerate(INPUT_SIZES):
            group = [row for row in rows if (row['camera'], row['light'], row['input_size']) == (camera, light, size)]
            color, marker = STYLE[size]
            # Small horizontal shift per input size so points at the same real distance do not hide each other
            ax.scatter([float(row['real_m']) + 0.04 * (i - 1) for row in group],
                       [float(row['estimated_m']) for row in group],
                       c=color, marker=marker, s=40, edgecolors='white', linewidths=1, label=f'input size {size}')
        ax.plot([0, 5], [0, 5], '--', color='#999999', linewidth=1, label='estimado = real')
        ax.set_xlim(0, 3.2)
        ax.set_ylim(0, 5)
        ax.set_title(f'{camera}, {light}' if light else camera)
        ax.grid(alpha=0.3)
    fig.supxlabel('Distancia real con huincha (m); cada input size está desplazado ±4 cm para que no se tapen')
    axes[0].set_ylabel('Distancia estimada por la demo (m)')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(DEMO_DIR / 'validacion_distancias.png', dpi=150)


if __name__ == '__main__':
    main()
