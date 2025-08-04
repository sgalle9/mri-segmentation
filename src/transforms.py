import inspect
import pkgutil
from typing import Any, Sequence

import torch
from torchvision.transforms import InterpolationMode, v2


class ToTensor:
    def __init__(self, dtype):
        self.dtype = dtype

    def __call__(self, imgs, labels=None):
        imgs = torch.from_numpy(imgs).to(self.dtype)

        if labels is not None:
            labels = torch.from_numpy(labels).long()
            return imgs, labels

        return imgs


class CropSlice:
    """Crops the MRI volumes along the slice axis, selecting slices from `start` to `end`."""

    def __init__(self, start: int, end: int):
        self.start = start
        self.end = end

    def __call__(self, imgs, labels=None):
        imgs = imgs[self.start : self.end]

        if labels is not None:
            labels = labels[self.start : self.end]
            return imgs, labels

        return imgs


class Resize:
    def __init__(
        self,
        size: Sequence[int] | int,
        img_interpolation=InterpolationMode.BILINEAR,
        label_interpolation=InterpolationMode.NEAREST,
        max_size: int | None = None,
        antialias: bool = True,
    ):
        self.size = size
        self.img_interpolation = img_interpolation
        self.label_interpolation = label_interpolation
        self.max_size = max_size
        self.antialias = antialias

    def __call__(self, imgs, labels=None):
        imgs = v2.functional.resize(imgs, self.size, self.img_interpolation, self.max_size, self.antialias)

        if labels is not None:
            labels = v2.functional.resize(labels, self.size, self.label_interpolation, self.max_size, self.antialias)
            return imgs, labels

        return imgs


def min_max_scaler(imgs, labels=None):
    """Scale tensor values to a [0, 1] range."""
    max_val, min_val = imgs.max(), imgs.min()
    imgs = (imgs - min_val) / (max_val - min_val)

    if labels is not None:
        return imgs, labels

    return imgs


def get_transforms(transforms_config: dict[str, Any]):
    """Constructs a torchvision transforms pipeline from a configuration dictionary."""

    if not transforms_config:
        # return v2.Compose([v2.Identity()])
        return None

    transform_list = []
    for name, params in transforms_config.items():
        transform_obj = pkgutil.resolve_name(name)

        # Resolve special string arguments.
        params = params.copy()
        for key, value in params.items():
            if isinstance(value, str) and "." in value:
                params[key] = pkgutil.resolve_name(value)

        # If it's a class, instantiate it.
        if inspect.isclass(transform_obj):
            transform_obj = transform_obj(**params)

        transform_list.append(transform_obj)
    return v2.Compose(transform_list)
