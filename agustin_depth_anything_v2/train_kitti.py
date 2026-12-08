# Adapted copy of Depth-Anything-V2/metric_depth/train.py: metric fine-tuning of vits on KITTI.
# Changes: single GPU (no torch.distributed), KITTI dataset with a train mode, project splits,
# fixed seeds, and a checkpoint every epoch that can be resumed with --resume.
import argparse
import logging
import os
import pprint
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import Compose

ROOT = Path(__file__).resolve().parents[1]
# metric_depth replaces this script's folder in sys.path: metric_depth/dataset/ has no __init__.py
# (namespace package), and Python prefers a regular module like my dataset.py anywhere on the path
sys.path[0] = str(ROOT / 'Depth-Anything-V2' / 'metric_depth')
from dataset.transform import Resize, NormalizeImage, PrepareForNet, Crop
from depth_anything_v2.dpt import DepthAnythingV2
from util.loss import SiLogLoss
from util.metric import eval_depth
from util.utils import init_log

SPLITS_DIR = ROOT / 'agustin_depth_anything_v2' / 'splits'
SEED = 0

parser = argparse.ArgumentParser(description='Depth Anything V2 metric fine-tuning on KITTI (single GPU)')

parser.add_argument('--img-size', default=518, type=int)
parser.add_argument('--min-depth', default=0.001, type=float)
parser.add_argument('--max-depth', default=80, type=float)
parser.add_argument('--epochs', default=40, type=int)
parser.add_argument('--bs', default=4, type=int)
parser.add_argument('--lr', default=0.000005, type=float)
parser.add_argument('--pretrained-from', default=str(ROOT / 'Depth-Anything-V2' / 'checkpoints' / 'depth_anything_v2_vits.pth'))
parser.add_argument('--save-path', default=str(ROOT / 'agustin_depth_anything_v2' / 'checkpoints'))
parser.add_argument('--resume', action='store_true', help='continue from <save-path>/latest.pth')
parser.add_argument('--n', default=4988, type=int, help='train split splits/train_n<n>.txt (make_kitti_split.py)')
parser.add_argument('--val-every', default=1, type=int, help='validate every this many epochs')


class KITTI(Dataset):
    # metric_depth/dataset/kitti.py with a train mode: same resize + random 518x518 crop as VKITTI2
    def __init__(self, filelist_path, mode, size=(518, 518)):
        self.mode = mode
        self.size = size

        with open(filelist_path, 'r') as f:
            self.filelist = f.read().splitlines()

        net_w, net_h = size
        self.transform = Compose([
            Resize(
                width=net_w,
                height=net_h,
                resize_target=True if mode == 'train' else False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ] + ([Crop(size[0])] if self.mode == 'train' else []))

    def __getitem__(self, item):
        # Split paths are relative to the project root
        img_path = str(ROOT / self.filelist[item].split(' ')[0])
        depth_path = str(ROOT / self.filelist[item].split(' ')[1])

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype('float32')

        sample = self.transform({'image': image, 'depth': depth})

        sample['image'] = torch.from_numpy(sample['image'])
        sample['depth'] = torch.from_numpy(sample['depth'])
        sample['depth'] = sample['depth'] / 256.0  # convert in meters

        sample['valid_mask'] = sample['depth'] > 0  # 0 = no LiDAR point

        sample['image_path'] = self.filelist[item].split(' ')[0]

        return sample

    def __len__(self):
        return len(self.filelist)


def main():
    args = parser.parse_args()

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    logger.info('{}\n'.format(pprint.pformat(vars(args))))
    os.makedirs(args.save_path, exist_ok=True)
    writer = SummaryWriter(args.save_path)

    # Fixed seeds (cudnn.benchmark still makes the run not bit-exact)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    cudnn.enabled = True
    cudnn.benchmark = True

    size = (args.img_size, args.img_size)
    trainset = KITTI(SPLITS_DIR / f'train_n{args.n}.txt', 'train', size=size)
    # persistent_workers: on Windows each epoch otherwise re-spawns the 4 workers (~25 s), which adds up with
    # the many short epochs of small n
    trainloader = DataLoader(trainset, batch_size=args.bs, pin_memory=True, num_workers=4, drop_last=True, shuffle=True,
                             persistent_workers=True)

    valset = KITTI(SPLITS_DIR / 'val.txt', 'val', size=size)
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=4, drop_last=True)

    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=args.max_depth)

    # Only the encoder ('pretrained.*') comes from the relative checkpoint; the metric head starts from scratch
    model.load_state_dict({k: v for k, v in torch.load(args.pretrained_from, map_location='cpu').items() if 'pretrained' in k}, strict=False)

    model.cuda()

    criterion = SiLogLoss().cuda()

    # Encoder at lr, head at 10 x lr
    optimizer = AdamW([{'params': [param for name, param in model.named_parameters() if 'pretrained' in name], 'lr': args.lr},
                       {'params': [param for name, param in model.named_parameters() if 'pretrained' not in name], 'lr': args.lr * 10.0}],
                      lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)

    total_iters = args.epochs * len(trainloader)

    previous_best = {'d1': 0, 'd2': 0, 'd3': 0, 'abs_rel': 100, 'sq_rel': 100, 'rmse': 100, 'rmse_log': 100, 'log10': 100, 'silog': 100}
    start_epoch = 0

    if args.resume:
        checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'), map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        previous_best = checkpoint['previous_best']
        start_epoch = checkpoint['epoch'] + 1
        logger.info(f'Resumed from epoch {checkpoint["epoch"]}')

    for epoch in range(start_epoch, args.epochs):
        logger.info('===========> Epoch: {:}/{:}, d1: {:.3f}, d2: {:.3f}, d3: {:.3f}'.format(epoch, args.epochs, previous_best['d1'], previous_best['d2'], previous_best['d3']))
        logger.info('===========> Epoch: {:}/{:}, abs_rel: {:.3f}, sq_rel: {:.3f}, rmse: {:.3f}, rmse_log: {:.3f}, '
                    'log10: {:.3f}, silog: {:.3f}'.format(
                        epoch, args.epochs, previous_best['abs_rel'], previous_best['sq_rel'], previous_best['rmse'],
                        previous_best['rmse_log'], previous_best['log10'], previous_best['silog']))

        model.train()
        total_loss = 0

        for i, sample in enumerate(trainloader):
            optimizer.zero_grad()

            img, depth, valid_mask = sample['image'].cuda(), sample['depth'].cuda(), sample['valid_mask'].cuda()

            if random.random() < 0.5:
                img = img.flip(-1)
                depth = depth.flip(-1)
                valid_mask = valid_mask.flip(-1)

            pred = model(img)

            loss = criterion(pred, depth, (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth))

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            iters = epoch * len(trainloader) + i

            # Poly learning-rate decay
            lr = args.lr * (1 - iters / total_iters) ** 0.9

            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * 10.0

            writer.add_scalar('train/loss', loss.item(), iters)

            if i % 100 == 0:
                logger.info('Iter: {}/{}, LR: {:.7f}, Loss: {:.3f}'.format(i, len(trainloader), optimizer.param_groups[0]['lr'], loss.item()))

        # Overwritten every epoch, before validation: weights + optimizer state, enough to resume after a
        # Colab disconnect (previous_best only feeds the log)
        checkpoint = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'previous_best': previous_best,
        }
        torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth'))

        # Validate only every --val-every epochs (small n -> many short epochs for the same number of iterations)
        if (epoch + 1) % args.val_every:
            continue

        model.eval()

        results = {'d1': torch.tensor([0.0]).cuda(), 'd2': torch.tensor([0.0]).cuda(), 'd3': torch.tensor([0.0]).cuda(),
                   'abs_rel': torch.tensor([0.0]).cuda(), 'sq_rel': torch.tensor([0.0]).cuda(), 'rmse': torch.tensor([0.0]).cuda(),
                   'rmse_log': torch.tensor([0.0]).cuda(), 'log10': torch.tensor([0.0]).cuda(), 'silog': torch.tensor([0.0]).cuda()}
        nsamples = torch.tensor([0.0]).cuda()

        for i, sample in enumerate(valloader):

            img, depth, valid_mask = sample['image'].cuda().float(), sample['depth'].cuda()[0], sample['valid_mask'].cuda()[0]

            with torch.no_grad():
                pred = model(img)
                # Prediction back to the original GT size (only the image was resized in val mode)
                pred = F.interpolate(pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]

            valid_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)

            if valid_mask.sum() < 10:
                continue

            cur_results = eval_depth(pred[valid_mask], depth[valid_mask])

            for k in results.keys():
                results[k] += cur_results[k]
            nsamples += 1

        logger.info('==========================================================================================')
        logger.info('{:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}'.format(*tuple(results.keys())))
        logger.info('{:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}'.format(*tuple([(v / nsamples).item() for v in results.values()])))
        logger.info('==========================================================================================')
        print()

        for name, metric in results.items():
            writer.add_scalar(f'eval/{name}', (metric / nsamples).item(), epoch)

        for k in results.keys():
            if k in ['d1', 'd2', 'd3']:
                previous_best[k] = max(previous_best[k], (results[k] / nsamples).item())
            else:
                previous_best[k] = min(previous_best[k], (results[k] / nsamples).item())


if __name__ == '__main__':
    main()
