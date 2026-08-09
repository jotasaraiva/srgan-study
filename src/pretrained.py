from pathlib import Path
import torch
from .models import BSRGAN, RealESRGAN


def download_pretrained_weights(url: str, dest_folder: Path | str) -> Path:
    """Download a checkpoint if not already present locally."""
    dest = Path(dest_folder) / Path(url).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Baixando pesos pré-treinados de {url} ...")
        torch.hub.download_url_to_file(url, str(dest))
    return dest


def _new_rrdbnet() -> RealESRGAN:
    return RealESRGAN(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)


def _new_rrdbnet_legacy() -> BSRGAN:
    return BSRGAN(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)


def load_real_esrgan_generator(device, weights_path: Path | str) -> RealESRGAN:

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))

    G = _new_rrdbnet()
    G.load_state_dict(state_dict, strict=True)
    G.to(device).eval()
    return G


def load_bsrgan_generator(device, weights_path: Path | str) -> BSRGAN:
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))

    G = _new_rrdbnet_legacy()
    G.load_state_dict(state_dict, strict=True)
    G.to(device).eval()
    return G
