# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

Final project for an advanced image processing course, built on top of Depth-Anything-V2 for monocular depth estimation (repo name suggests a macro-photography focus).

- `Depth-Anything-V2/` is the **unmodified upstream code** (commit `a561b849`, committed as-is). Treat it as a vendored reference; keep project-specific work out of it where possible so diffs against upstream stay meaningful.
- `agustin_depth_anything_v2/` is the (currently empty) directory for the project's own code.
- `datasets/` (git-ignored) holds evaluation data: `nyu_depth_v2/nyu_depth_v2_labeled.mat` + `splits.mat` (MATLAB v7.3 → read with `h5py`; `scipy.io` works for `splits.mat`), and `kitti/depth_selection/` (`val_selection_cropped/` has `image/`, `groundtruth_depth/`, `velodyne_raw/`, `intrinsics/`; KITTI depth PNGs are uint16, meters = value / 256, 0 = invalid).
- `prompts/` contains (currently empty) notes on AI usage (`registro_ia.md`) and CLAUDE.md variants.
- `*.pth` checkpoints are git-ignored. Only `Depth-Anything-V2/checkpoints/depth_anything_v2_vits.pth` (relative/affine-invariant, Small) is present; metric checkpoints are not downloaded.

## Environment and commands

Managed with **uv** at the repo root (Python 3.11, PyTorch from the CUDA 13.0 wheel index configured in `pyproject.toml`). There are no tests, linters or build steps.

```bash
uv sync                                   # create/update .venv
uv add <pkg>                              # add a dependency (don't pip install)
```

Upstream scripts load checkpoints via relative paths (`checkpoints/...`), so run them from inside `Depth-Anything-V2/` (or `metric_depth/` for metric scripts):

```bash
cd Depth-Anything-V2
uv run python run.py --encoder vits --img-path assets/examples --outdir depth_vis [--pred-only] [--grayscale] [--input-size 518]
uv run python run_video.py --encoder vits --video-path assets/examples_video --outdir video_depth_vis
```

`--img-path` accepts a single image, a directory (recursive glob), or a `.txt` list of paths. `app.py` (Gradio demo) and `metric_depth/depth_to_pointcloud.py` (open3d) need packages not in `pyproject.toml`.

## Architecture (upstream)

- `depth_anything_v2/dpt.py` — `DepthAnythingV2` = DINOv2 ViT encoder (`dinov2.py`, `dinov2_layers/`) + `DPTHead`. Four intermediate encoder layers (indices depend on encoder size) are reassembled to multi-scale features and fused (`util/blocks.py`). Encoder configs (`features`, `out_channels`) per `vits/vitb/vitl/vitg` are duplicated in each script's `model_configs` dict and must match the checkpoint.
- `infer_image(bgr_uint8, input_size=518)` is the inference entry point: BGR→RGB, resize keeping aspect with lower side ≥ `input_size` and both sides multiple of 14 (`util/transform.py`), ImageNet normalization, forward, bilinear upsample back to the original HxW. Device is auto-selected inside `image2tensor` (cuda → mps → cpu).
- **Relative model output is affine-invariant inverse depth (disparity)**, passed through ReLU — larger = closer, unknown scale/shift. Evaluating against metric GT (NYU/KITTI) requires scale-and-shift alignment (usually in disparity space) before computing metrics.
- `metric_depth/` contains a **separate copy** of `depth_anything_v2/`; the only difference is the head ending in `Sigmoid` and output multiplied by `max_depth` (20 indoor/Hypersim, 80 outdoor/VKITTI) → depth in meters. Do not mix checkpoints between the two copies.
- `metric_depth/train.py` fine-tunes from a relative checkpoint (`--pretrained-from`) with `SiLogLoss` (`util/loss.py`); designed for `torch.distributed` launch (`dist_train.sh`). Dataset classes (`dataset/*.py`) read space-separated `image_path depth_path` split files. `util/metric.py::eval_depth` computes standard metrics (d1–d3, abs_rel, sq_rel, rmse, rmse_log, log10, silog) on already-masked tensors.
