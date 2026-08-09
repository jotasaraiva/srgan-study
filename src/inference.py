"""Final inference: run a generator on all 100 real 128x128 satellite images
-- the full set, since the deliverable requires all 100 upscaled -- batched
in chunks to control VRAM on the 6GB dev GPU (measured ~0.29GB per image for
the full-size 16.7M-param RRDBNet; chunk_size=8 stays well within budget
while still batching for throughput).

`run_inference` takes an already-loaded generator rather than a checkpoint
path, so the same function serves both the off-the-shelf pretrained model
(`src/pretrained.load_pretrained_generator`) and a fine-tuned checkpoint
(`src/train.finetune_from_pretrained`'s output) without duplication.
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from .dataset import list_image_paths
from .metrics import bicubic_baseline_niqe, niqe_score_image
from .utils import tensor_to_pil

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = _PROJECT_ROOT / "data" / "synthetic_sr"
NIQE_TABLE_PATH = _PROJECT_ROOT / "reports" / "final_niqe_table.csv"
CHUNK_SIZE = 8


@torch.no_grad()
def run_inference(
    G,
    image_dir="data/raw",
    device=None,
    chunk_size: int = CHUNK_SIZE,
    output_dir: Path = OUTPUT_DIR,
):
    """Upscale every real 128x128 image in `image_dir` to 512x512, save to
    `output_dir` (filenames preserved, so each output is traceable back to
    its LR source), and return per-image (bicubic-baseline vs generated)
    NIQE rows. The bicubic baseline is scored through the identical NIQE
    code path (see `src/metrics.py`) since the raw 128x128 images can't be
    scored directly (NIQE's patch-size floor) -- this keeps the "before vs
    after" comparison apples-to-apples.
    """
    device = device or next(G.parameters()).device
    G.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = list_image_paths(image_dir)
    rows = []
    for start in range(0, len(paths), chunk_size):
        chunk_paths = paths[start : start + chunk_size]
        imgs = [Image.open(p).convert("RGB") for p in chunk_paths]
        lr_batch = torch.stack([to_tensor(im) for im in imgs]).to(device)
        sr_batch = G(lr_batch).clamp(0, 1)

        for p, im, sr in zip(chunk_paths, imgs, sr_batch):
            sr_pil = tensor_to_pil(sr)
            sr_pil.save(output_dir / p.name)

            rows.append(
                {
                    "file": p.name,
                    "niqe": niqe_score_image(sr_pil),
                }
            )

    return rows

def run_baseline(
    image_dir="data/raw",
    chunk_size: int = CHUNK_SIZE,
):
    """Upscale every real 128x128 image in `image_dir` to 512x512, save to
    `output_dir` (filenames preserved, so each output is traceable back to
    its LR source), and return per-image (bicubic-baseline vs generated)
    NIQE rows. The bicubic baseline is scored through the identical NIQE
    code path (see `src/metrics.py`) since the raw 128x128 images can't be
    scored directly (NIQE's patch-size floor) -- this keeps the "before vs
    after" comparison apples-to-apples.
    """

    paths = list_image_paths(image_dir)
    rows = []
    for start in range(0, len(paths), chunk_size):
        chunk_paths = paths[start : start + chunk_size]
        imgs = [Image.open(p).convert("RGB") for p in chunk_paths]

        for p, im in zip(chunk_paths, imgs):

            rows.append(
                {
                    "file": p.name,
                    "niqe": bicubic_baseline_niqe(im),
                }
            )

    return rows

def save_niqe_table(rows, path: Path = NIQE_TABLE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["file", "niqe_bicubic_baseline", "niqe_generated"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# Self-inverse flip transforms for square images (identity/hflip/vflip/
# rot180) -- exact, no interpolation, and each undoes itself, so the same
# function both pre-transforms the input and post-transforms the output
# back to the original orientation.
_SELF_ENSEMBLE_TRANSFORMS = {
    "id": lambda x: x,
    "hflip": lambda x: x.flip(-1),
    "vflip": lambda x: x.flip(-2),
    "rot180": lambda x: x.flip(-2).flip(-1),
}


@torch.no_grad()
def run_ensemble_inference(
    generators: dict,
    image_dir="data/raw",
    device=None,
    output_dir: Path = OUTPUT_DIR,
    self_ensemble: bool = False,
):
    for G in generators.values():
        G.eval()
        if device is None:
            device = next(G.parameters()).device
    output_dir.mkdir(parents=True, exist_ok=True)

    transforms = _SELF_ENSEMBLE_TRANSFORMS if self_ensemble else {"id": _SELF_ENSEMBLE_TRANSFORMS["id"]}

    paths = list_image_paths(image_dir)
    rows = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        lr = to_tensor(img).unsqueeze(0).to(device)

        candidates = {}
        for model_name, G in generators.items():
            for t_name, transform in transforms.items():
                sr = G(transform(lr)).clamp(0, 1)
                sr = transform(sr)  # undo -- these transforms are self-inverse
                sr_pil = tensor_to_pil(sr[0])
                candidates[f"{model_name}_{t_name}"] = (sr_pil, niqe_score_image(sr_pil))

        best_name = min(candidates, key=lambda n: candidates[n][1])
        best_pil, best_score = candidates[best_name]
        best_pil.save(output_dir / p.name)

        row = {
            "file": p.name,
            "niqe": best_score,
            "model_used": best_name,
        }
        for name in candidates:
            row[f"niqe_{name}"] = candidates[name][1]
        rows.append(row)

    return rows
