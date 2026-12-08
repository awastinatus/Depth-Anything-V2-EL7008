import random
import sys

import matplotlib.pyplot as plt
import numpy as np

from dataset import KITTI_IMAGES, NYU_TEST_IDX, load_kitti, load_nyu
from model import load_model


def main_depth(dataset, encoder='vits'):
    if dataset == 'nyu':
        idx = random.randrange(len(NYU_TEST_IDX))
        image, depth_gt, valid = load_nyu(idx)
    else:
        idx = random.randrange(len(KITTI_IMAGES))
        image, depth_gt, valid = load_kitti(idx)

    model = load_model(encoder)

    pred = model.infer_image(image)  # BGR uint8 in, relative inverse depth (disparity) out

    print(f'{dataset} idx={idx}, encoder={encoder}')
    for name, arr in [('image', image), ('depth_gt', depth_gt), ('pred', pred)]:
        print(f'{name:9s} shape={arr.shape} dtype={arr.dtype} min={arr.min():.3f} max={arr.max():.3f}')

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    axs[0].imshow(image[..., ::-1])  # BGR -> RGB for display
    axs[0].set_title(f'RGB ({dataset} idx={idx})')
    # Opposite colormaps: GT is depth (small = near), pred is disparity (large = near) -> near is red in both
    im = axs[1].imshow(np.ma.masked_array(depth_gt, ~valid), cmap='Spectral')
    axs[1].set_title('GT depth (invalid masked)')
    fig.colorbar(im, ax=axs[1], label='m')
    im = axs[2].imshow(pred, cmap='Spectral_r')
    axs[2].set_title(f'Depth Anything V2 {encoder}')
    fig.colorbar(im, ax=axs[2], label='relative disparity')
    plt.show()


if __name__ == '__main__':
    main_depth(sys.argv[1])
