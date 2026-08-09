"""Hand-written blind-SR degradation pipeline: blur + downsample + noise +
Funções de utilidade para degradação artificial das imagens.
"""

import io
import random

import numpy as np
from PIL import Image, ImageFilter

# PIL's BOX filter is the closest equivalent to cv2's INTER_AREA.
_INTERP_METHODS = [Image.BICUBIC, Image.BILINEAR, Image.BOX]


def _blur(img: Image.Image) -> Image.Image:
    if random.random() < 0.9:
        sigma = random.uniform(0.2, 1.6)
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    return img


def _downsample(img: Image.Image, scale: int) -> Image.Image:
    w, h = img.size
    method = random.choice(_INTERP_METHODS)
    return img.resize((w // scale, h // scale), resample=method)


def _add_noise(img: Image.Image) -> Image.Image:
    if random.random() < 0.8:
        arr = np.asarray(img).astype(np.float32) / 255.0
        sigma = random.uniform(2 / 255, 10 / 255)
        arr = arr + np.random.normal(0.0, sigma, arr.shape).astype(np.float32)
        arr = np.clip(arr, 0.0, 1.0)
        img = Image.fromarray((arr * 255).astype(np.uint8))
    return img


def _jpeg_recompress(img: Image.Image) -> Image.Image:
    if random.random() < 0.7:
        quality = random.randint(30, 95)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def degrade(hr_patch: Image.Image, scale: int = 4) -> Image.Image:
    """Combinação de funções de degradação para gerar uma imagem de baixa resolução a partir de um patch de alta resolução.
    Operações: suavização, downsampling, adição de ruído e recompressão JPEG."""
    img = hr_patch
    img = _blur(img)
    img = _downsample(img, scale)
    img = _add_noise(img)
    img = _jpeg_recompress(img)
    return img
