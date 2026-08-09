"""Shared utilities: reproducibility and tensor/PIL/visualization helpers
used by both the training loop's periodic sanity checks and the final
notebook."""

import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor
from torchvision.utils import make_grid


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    return to_pil_image(t.clamp(0, 1).cpu())


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    return to_tensor(img)