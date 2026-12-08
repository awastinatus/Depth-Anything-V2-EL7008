import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KITTI = ROOT / 'datasets' / 'kitti'
SPLITS_DIR = Path(__file__).resolve().parent / 'splits'
SEED = 0


def line(image, depth):
    # Paths relative to the project root, with '/' so they also work on Colab (Linux)
    return f'{image.relative_to(ROOT).as_posix()} {depth.relative_to(ROOT).as_posix()}'


def main(n):
    # Train: every GT map of the downloaded drives, paired with its raw image (same drive and frame number)
    # GT: data_depth_annotated/train/<drive>/proj_depth/groundtruth/image_02/<frame>.png
    # Image: raw/<date>/<drive>/image_02/data/<frame>.png
    pairs = []
    for depth in sorted((KITTI / 'data_depth_annotated' / 'train').glob('*/proj_depth/groundtruth/image_02/*.png')):
        drive = depth.parents[3].name
        pairs.append(line(KITTI / 'raw' / drive[:10] / drive / 'image_02' / 'data' / depth.name, depth))
    # Fixed seed -> same permutation on every run; the first n of it are nested subsets
    # (n = 1000 is contained in n = 2500, which is contained in n = 4988)
    permutation = np.random.default_rng(SEED).permutation(len(pairs))
    train = sorted(pairs[i] for i in permutation[:n])

    # Val: the 1000 images of val_selection_cropped (drives disjoint from train/)
    val_dir = KITTI / 'depth_selection' / 'val_selection_cropped'
    val = [line(image, val_dir / 'groundtruth_depth' / image.name.replace('_sync_image_', '_sync_groundtruth_depth_'))
           for image in sorted((val_dir / 'image').glob('*.png'))]

    SPLITS_DIR.mkdir(exist_ok=True)
    (SPLITS_DIR / f'train_n{n}.txt').write_text('\n'.join(train) + '\n')
    (SPLITS_DIR / 'val.txt').write_text('\n'.join(val) + '\n')
    print(f'train: {len(train)} of {len(pairs)} pairs, val: {len(val)}')


if __name__ == '__main__':
    main(int(sys.argv[1]))
