import torch

from dataset import load_nyu
from model import load_model

# Modules from TASKS0 #3, in execution order. The whole model can't be hooked: infer_image calls
# self.forward() directly, which skips hooks. patch_embed's input is the output of image2tensor.
MODULES = (
    ['pretrained.patch_embed']
    + [f'pretrained.blocks.{i}' for i in [2, 5, 8, 11]]
    + ['pretrained.norm', 'depth_head']
    + [f'depth_head.projects.{i}' for i in range(4)]
    + [f'depth_head.resize_layers.{i}' for i in range(4)]
    + [f'depth_head.scratch.layer{i}_rn' for i in range(1, 5)]
    + [f'depth_head.scratch.refinenet{i}' for i in [4, 3, 2, 1]]
    + ['depth_head.scratch.output_conv1', 'depth_head.scratch.output_conv2']
)


def shapes(x):
    # Tensors -> shape list; tuples (e.g. the (patch_tokens, cls_token) pairs) -> nested lists; ints as is
    if torch.is_tensor(x):
        return list(x.shape)
    if isinstance(x, (tuple, list)):
        return [shapes(v) for v in x]
    return x


def hook(name):
    return lambda module, inputs, output: print(f'{name}\n    in:  {shapes(inputs)}\n    out: {shapes(output)}')


model = load_model('vits')

modules = dict(model.named_modules())
for name in MODULES:
    modules[name].register_forward_hook(hook(name))

image, _, _ = load_nyu(0)
print(f'raw image: {list(image.shape)} {image.dtype}')
# Hooks print when each module finishes, so 'depth_head' appears after its submodules
depth = model.infer_image(image)
print(f'infer_image output: {list(depth.shape)} {depth.dtype}')
