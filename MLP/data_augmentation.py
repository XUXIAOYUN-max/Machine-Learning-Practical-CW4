import random
from typing import Iterable, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F


LabelLike = Union[torch.Tensor, np.ndarray]
PALETTE = [
    0xEE,
    0xEE,
    0xEC,
    0xFC,
    0xAF,
    0x3E,
    0x2E,
    0x34,
    0x36,
    0x20,
    0x4A,
    0x87,
    0xA4,
    0x00,
    0x00,
] + [0] * 753


def pad_if_smaller(img, size, fill=0):
    min_size = min(img.size)
    if min_size < size:
        ow, oh = img.size
        padh = size - oh if oh < size else 0
        padw = size - ow if ow < size else 0
        img = F.pad(img, (0, 0, padw, padh), fill=fill)
    return img


class Compose(object):
    def __init__(self, transforms: Iterable):
        self.transforms = transforms

    def __call__(self, image, target):
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target


class Resize(T.Resize):
    def __call__(self, image, target):
        return F.resize(image, self.size, self.interpolation), F.resize(
            target, self.size, interpolation=T.InterpolationMode.NEAREST
        )
        # UserWarning: Argument interpolation should be of type
        ## T.Resize((224, 224), T.InterpolationMode.BICUBIC)


class RandomHorizontalFlip(object):
    def __init__(self, flip_prob=0.5):
        self.flip_prob = flip_prob

    def __call__(self, image, target):
        if random.random() < self.flip_prob:
            image = F.hflip(image)
            target = F.hflip(target)
        return image, target


class RandomCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, image, target):
        image = pad_if_smaller(image, self.size)
        target = pad_if_smaller(target, self.size, fill=13)
        crop_params = T.RandomCrop.get_params(image, (self.size, self.size))
        image = F.crop(image, *crop_params)
        target = F.crop(target, *crop_params)
        return image, target


class CenterCrop(T.CenterCrop):
    def __call__(self, image, target):
        return super().__call__(image), super().__call__(target)


class Normalize(T.Normalize):
    def __call__(self, image, target):
        return super().__call__(image), target


class ColorJitter(T.ColorJitter):
    def __call__(self, image, target):
        return super().__call__(image), target


class RandomResizedCrop(T.RandomResizedCrop):
    def __call__(self, image, target):
        i, j, h, w = self.get_params(image, self.scale, self.ratio)
        return F.resized_crop(
            image, i, j, h, w, self.size, self.interpolation
        ), F.resized_crop(
            target, i, j, h, w, self.size, T.InterpolationMode.NEAREST
        )


### Use InterpolationMode.NEAREST for segmentation labels to avoid class mixing.


def label_to_tensor(lbl):
    """
    Reads a PIL pallet Image img and convert the indices to a pytorch tensor
    """
    return torch.as_tensor(
        np.array(lbl, np.uint8, copy=True)
    )  #### creates problems if copy=False, but does this cause memory issues???


def _ensure_2d_label_array(lbl: LabelLike) -> np.ndarray:
    if not (isinstance(lbl, torch.Tensor) or isinstance(lbl, np.ndarray)):
        raise TypeError("lbl should be Tensor or ndarray. Got {}.".format(type(lbl)))

    if isinstance(lbl, torch.Tensor):
        if lbl.ndimension() != 2:
            raise ValueError(
                "lbl should be 2 dimensional. Got {} dimensions.".format(
                    lbl.ndimension()
                )
            )
        return lbl.detach().cpu().numpy()

    if lbl.ndim != 2:
        raise ValueError("lbl should be 2 dimensional. Got {} dimensions.".format(lbl.ndim))
    return lbl


def label_to_pil_image(lbl: LabelLike):
    """
    Creates a PIL pallet Image from a pytorch tensor of labels
    """
    lbl_array = _ensure_2d_label_array(lbl)
    im = Image.fromarray(lbl_array.astype(np.uint8), mode="P")
    im.putpalette(PALETTE)
    return im


class ToTensor(object):
    def __call__(self, image, label):
        return F.to_tensor(image), label_to_tensor(label)
