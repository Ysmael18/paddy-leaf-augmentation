"""Augmentation strategies A0-A5 from the proposal. Validation/test images are never augmented."""
import torch
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class AddGaussianNoise:
    """Adds Gaussian pixel noise (std 0.05 on a 0-1 scale) to half of the images."""

    def __init__(self, std=0.05, p=0.5):
        self.std, self.p = std, p

    def __call__(self, x):
        if torch.rand(1).item() < self.p:
            x = (x + torch.randn_like(x) * self.std).clamp(0, 1)
        return x


def get_transform(name, size, train=True):
    to_t, norm = T.ToTensor(), T.Normalize(MEAN, STD)
    if not train or name == "none":                       # A0 baseline: resize + normalize only
        return T.Compose([to_t, norm])
    geometric = [T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                 T.RandomVerticalFlip(), T.RandomRotation(30)]
    photometric = [T.ColorJitter(0.3, 0.3, 0.3, 0.05)]
    if name == "geometric":                               # A1
        return T.Compose(geometric + [to_t, norm])
    if name == "color":                                   # A2 photometric
        return T.Compose(photometric + [to_t, norm])
    if name == "noise_blur":                              # A3
        return T.Compose([T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.5),
                          to_t, AddGaussianNoise(0.05, 0.5), norm])
    if name == "geometric_color":                         # A4
        return T.Compose(geometric + photometric + [to_t, norm])
    if name == "randaugment_erasing":                     # A5
        return T.Compose([T.RandAugment(), to_t, norm,
                          T.RandomErasing(p=0.5, scale=(0.02, 0.2), value=0)])
    raise ValueError(f"unknown augmentation: {name}")
