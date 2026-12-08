import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DPTForDepthEstimation, DPTImageProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Depth-Anything-V2'))
from depth_anything_v2.dpt import DepthAnythingV2

# Must match the checkpoint (same values as model_configs in Depth-Anything-V2/run.py)
MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
}

# Same device that image2tensor picks, so model and input end up together
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


class MiDaS:
    """MiDaS v3.1 BEiT-L-512 with the same infer_image interface as DepthAnythingV2."""

    def __init__(self):
        # Hugging Face default squashes every image to 512x512; keep the aspect ratio like the official
        # MiDaS repo (sides stay multiples of 32, from the model's config)
        self.processor = DPTImageProcessor.from_pretrained('Intel/dpt-beit-large-512', keep_aspect_ratio=True)
        self.model = DPTForDepthEstimation.from_pretrained('Intel/dpt-beit-large-512').to(DEVICE).eval()

    @torch.no_grad()
    def infer_image(self, raw_image):
        """BGR uint8 HxWx3 in, relative inverse depth (disparity) HxW out."""
        rgb = np.ascontiguousarray(raw_image[..., ::-1])  # the processor expects RGB
        inputs = self.processor(images=rgb, return_tensors='pt').to(DEVICE)
        pred = self.model(**inputs).predicted_depth  # [1, h, w] at the network's resolution
        # Back to the original size, as in the model card example
        pred = F.interpolate(pred[:, None], raw_image.shape[:2], mode='bicubic', align_corners=False)[0, 0]
        return pred.cpu().numpy()


def load_model(encoder):
    if encoder == 'midas':
        return MiDaS()
    model = DepthAnythingV2(**MODEL_CONFIGS[encoder])
    model.load_state_dict(torch.load(ROOT / 'Depth-Anything-V2' / 'checkpoints' / f'depth_anything_v2_{encoder}.pth', map_location='cpu'))
    return model.to(DEVICE).eval()
