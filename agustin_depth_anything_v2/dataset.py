from pathlib import Path

import cv2
import h5py
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]

NYU_MAT = ROOT / 'datasets' / 'nyu_depth_v2' / 'nyu_depth_v2_labeled.mat'
# MATLAB indices start at 1 -> subtract 1 for Python
NYU_TEST_IDX = sio.loadmat(ROOT / 'datasets' / 'nyu_depth_v2' / 'splits.mat')['testNdxs'].ravel() - 1

KITTI_DIR = ROOT / 'datasets' / 'kitti' / 'depth_selection' / 'val_selection_cropped'
KITTI_IMAGES = sorted((KITTI_DIR / 'image').glob('*.png'))


def load_nyu(idx):
    """idx in [0, 654): position in the NYU test split. Returns BGR uint8 image, depth in meters, valid mask."""
    with h5py.File(NYU_MAT, 'r') as f:
        i = NYU_TEST_IDX[idx]
        # h5py reads MATLAB arrays with reversed axes: images[i] is [C, W, H] (RGB), rawDepths[i] is [W, H]
        image = np.ascontiguousarray(f['images'][i][::-1].T)  # RGB -> BGR, then [H, W, C]
        depth = f['rawDepths'][i].T
    valid = (depth > 1e-3) & (depth <= 10)
    return image, depth, valid


def load_kitti(idx):
    """idx in [0, 1000): image in val_selection_cropped. Returns BGR uint8 image, depth in meters, valid mask."""
    image_path = KITTI_IMAGES[idx]
    gt_path = KITTI_DIR / 'groundtruth_depth' / image_path.name.replace('_sync_image_', '_sync_groundtruth_depth_')
    image = cv2.imread(str(image_path))  # BGR uint8
    # devkit readme: uint16 PNG, meters = value / 256, 0 = invalid
    depth = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
    valid = (depth > 1e-3) & (depth <= 80)
    return image, depth, valid
