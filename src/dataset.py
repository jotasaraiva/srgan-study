"""
Dataset PyTorch para as imagens de satélite.
"""

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from .degrade import degrade

HR_CROP = 96
SCALE = 4


def list_image_paths(image_dir="data"):
    return sorted(Path(image_dir).glob("*.jpeg"))

def train_val_split(image_dir="data", n_holdout=10, seed=42):
    """Split com holdout aleatório de imagens de satélite para treino/validação, 
    com número de validação fixo devido ao tamanho limitado do dataset."""
    paths = list_image_paths(image_dir)
    shuffled = paths[:]
    random.Random(seed).shuffle(shuffled)
    val_paths = sorted(shuffled[:n_holdout])
    train_paths = sorted(shuffled[n_holdout:])
    return train_paths, val_paths

class SatelliteSRDataset(Dataset):
    """Classe do dataset das imagens de satélite para super-resolução.
    virtual_epoch_size: tamanho virtual do dataset, para que cada época tenha o mesmo número de iterações,
    mesmo que o número de imagens seja menor.
    __getitem__ retorna um par (lr, hr) de patches de uma imagem, onde lr é a imagem degradada e hr é a imagem original.
    """

    def __init__(
        self,
        image_paths,
        virtual_epoch_size: int = 3200,
        hr_crop: int = HR_CROP,
        scale: int = SCALE,
    ):
        self.paths = list(image_paths)
        if not self.paths: raise ValueError("Nenhuma imagem encontrada.")
        
        self.virtual_epoch_size = virtual_epoch_size
        self.hr_crop = hr_crop
        self.scale = scale
        self._images = [Image.open(p).convert("RGB") for p in self.paths]

    def _mirror_rotation(self, img: Image.Image) -> Image.Image:
        """Espelha e/ou rotaciona a imagem para aumento de dados."""
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        k = random.choice([0, 1, 2, 3])
        if k:
            img = img.rotate(90 * k)
        return img

    def __len__(self):
        return self.virtual_epoch_size

    def __getitem__(self, idx):
        img = random.choice(self._images)
        w, h = img.size
        x = random.randint(0, w - self.hr_crop)
        y = random.randint(0, h - self.hr_crop)
        hr = img.crop((x, y, x + self.hr_crop, y + self.hr_crop))
        hr = self._mirror_rotation(hr)
        lr = degrade(hr, scale=self.scale)
        return to_tensor(lr), to_tensor(hr)
