import os
import torch
import csv
import pickle
import random
import math
import numbers
from collections.abc import Sequence
import numpy as np
import torch.utils.data as data
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler
from torchvision.transforms.functional import InterpolationMode
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as F
from typing import List, Optional, Tuple, Union
from torch import Tensor
import warnings

LABEL_DICT = {'0': 0, '0-6': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9}
LABEL_NOMASK = []


class CategoryMaskDataset(data.Dataset):
    """
    注意, 这里是给 SAM 的 dataloader, 数据是直接输给 Sam model 的 forward, 而不是 predictor 的 predict
    令 batchsize 为样本数目, 那么 __getitem__ 里面需要形成一个 dictionary, 包含每一张图(resize到1024, 形状换成[3, H, W]), 每一张图的原图大[H, W], 每一张图的 prompt
        {
            图像: resize到1024, 形状换成[3, H, W]
            对于 point_prompt: 每一张图可以输入多个点, [N, 2]  以及 点标签 [N], 需要注意的是, 要给它们添加一个 1 维度 unsqueeze(0) [1, N, 2]  [1, N], 并且还要把他们弄成一个 tuple(coord, label)
            对于 boxes_prompt: 每一张图只能输入一个框, [4], 这 4 个数代表左上角的x,y坐标以及右下角的x,y坐标, 同样需要添加一个维度 [1, 4]
            对于 masks_prompt: 每一张图只能输入一个 mask, [1, H, W], 同样需要添加一个维度 [1, 1, H, W]

            需要注意的是, 对图像进行resize之后, 需要对point和box的坐标进行同样的resize操作(具体可以参考 Sampredictor里面的操作)
        }
    然后送给Sam模型进行训练时, 需要根据 batchsize 进行循环, 将每一个样本的 dictionary 堆叠成 batchsize 大小的 list
    """
    def __init__(self, data_path, img_size=1024, mask_size=256):
        data_file = open(data_path)

        self.img_size = img_size
        self.mask_size = mask_size

        self.images = []
        self.masks = []
        self.labels = []
        self.true_labels = []

        try:
            text_lines = data_file.readlines()
            for i in text_lines:
                i = i.strip()
                self.images.append(i.split(' ')[0])
                self.masks.append(i.split(' ')[1])
                self.labels.append(i.split(' ')[2])
        finally:
            data_file.close()

    def __getitem__(self, ind):  # 每一张图像都是这么形成一个字典结构
        img_path = self.images[ind]
        mask_path = self.masks[ind]
        label_str = self.labels[ind]

        image_pil = Image.open(img_path).convert("RGB")
        orig_h, orig_w = image_pil.height, image_pil.width
        original_size = torch.tensor([orig_h, orig_w], dtype=torch.int64)

        image_pil = image_pil.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        image_np = np.array(image_pil, dtype=np.float32)

        image = torch.from_numpy(image_np).permute(2, 0, 1)   # [3, H, W]

        mask_pil = Image.open(mask_path).convert("L")
        mask_pil = mask_pil.resize((self.mask_size, self.mask_size), resample=Image.NEAREST)
        mask_np = np.array(mask_pil, dtype=np.float32)        # [Hm, Wm]

        mask_inputs = torch.from_numpy(mask_np)[None, :, :]   # [1,256,256]

        label = LABEL_DICT[label_str]   # int

        sample = {
            "image": image,                   # 3xH'xW'
            "original_size": original_size,   # (H_orig, W_orig)
            "mask_inputs": mask_inputs,       # 1xHm×Wm, 这里 B=1
        }
        return sample, label

    def __len__(self):
        return len(self.images)



class CategoryDataset(data.Dataset):
    def __init__(self, data_path, transforms):
        data_file = open(data_path)

        self.transforms = transforms

        self.images = []
        self.labels = []
        self.true_labels = []
    
        try:
            text_lines = data_file.readlines()
            for i in text_lines:
                i = i.strip()
                self.images.append(i.split(' ')[0])
                self.labels.append(int(i.split(' ')[1]))
                # self.true_labels.append(int(i.split(' ')[2]))
        finally:
            data_file.close()

    def __getitem__(self, ind):
        image = Image.open(self.images[ind])
        label = self.labels[ind]
        # true_label = self.true_labels[ind]
        image = self.transforms(image)

        return image, label

    def __len__(self):
        return len(self.images)


def _setup_size(size, error_msg):
    if isinstance(size, numbers.Number):
        return int(size), int(size)

    if isinstance(size, Sequence) and len(size) == 1:
        return size[0], size[0]

    if len(size) != 2:
        raise ValueError(error_msg)

    return size



class RandomResizedCrop(torch.nn.Module):
    """Crop a random portion of image and resize it to a given size.

    If the image is torch Tensor, it is expected
    to have [..., H, W] shape, where ... means an arbitrary number of leading dimensions

    A crop of the original image is made: the crop has a random area (H * W)
    and a random aspect ratio. This crop is finally resized to the given
    size. This is popularly used to train the Inception networks.

    Args:
        size (int or sequence): expected output size of the crop, for each edge. If size is an
            int instead of sequence like (h, w), a square output size ``(size, size)`` is
            made. If provided a sequence of length 1, it will be interpreted as (size[0], size[0]).

            .. note::
                In torchscript mode size as single int is not supported, use a sequence of length 1: ``[size, ]``.
        scale (tuple of float): Specifies the lower and upper bounds for the random area of the crop,
            before resizing. The scale is defined with respect to the area of the original image.
        ratio (tuple of float): lower and upper bounds for the random aspect ratio of the crop, before
            resizing.
        interpolation (InterpolationMode): Desired interpolation enum defined by
            :class:`torchvision.transforms.InterpolationMode`. Default is ``InterpolationMode.BILINEAR``.
            If input is Tensor, only ``InterpolationMode.NEAREST``, ``InterpolationMode.NEAREST_EXACT``,
            ``InterpolationMode.BILINEAR`` and ``InterpolationMode.BICUBIC`` are supported.
            The corresponding Pillow integer constants, e.g. ``PIL.Image.BILINEAR`` are accepted as well.
        antialias (bool, optional): Whether to apply antialiasing.
            It only affects **tensors** with bilinear or bicubic modes and it is
            ignored otherwise: on PIL images, antialiasing is always applied on
            bilinear or bicubic modes; on other modes (for PIL images and
            tensors), antialiasing makes no sense and this parameter is ignored.
            Possible values are:

            - ``True`` (default): will apply antialiasing for bilinear or bicubic modes.
              Other mode aren't affected. This is probably what you want to use.
            - ``False``: will not apply antialiasing for tensors on any mode. PIL
              images are still antialiased on bilinear or bicubic modes, because
              PIL doesn't support no antialias.
            - ``None``: equivalent to ``False`` for tensors and ``True`` for
              PIL images. This value exists for legacy reasons and you probably
              don't want to use it unless you really know what you are doing.

            The default value changed from ``None`` to ``True`` in
            v0.17, for the PIL and Tensor backends to be consistent.
    """

    def __init__(
        self,
        size,
        scale=(0.08, 1.0),
        ratio=(3.0 / 4.0, 4.0 / 3.0),
        interpolation=InterpolationMode.BILINEAR,
        antialias: Optional[bool] = True,
    ):
        super().__init__()
        self.size = _setup_size(size, error_msg="Please provide only two dimensions (h, w) for size.")

        if not isinstance(scale, Sequence):
            raise TypeError("Scale should be a sequence")
        if not isinstance(ratio, Sequence):
            raise TypeError("Ratio should be a sequence")
        if (scale[0] > scale[1]) or (ratio[0] > ratio[1]):
            warnings.warn("Scale and ratio should be of kind (min, max)")

        self.interpolation = interpolation
        self.scale = scale
        self.ratio = ratio

    @staticmethod
    def get_params(img: Tensor, scale: List[float], ratio: List[float]) -> Tuple[int, int, int, int]:
        """Get parameters for ``crop`` for a random sized crop.

        Args:
            img (PIL Image or Tensor): Input image.
            scale (list): range of scale of the origin size cropped
            ratio (list): range of aspect ratio of the origin aspect ratio cropped

        Returns:
            tuple: params (i, j, h, w) to be passed to ``crop`` for a random
            sized crop.
        """
        width, height = F._get_image_size(img)
        area = height * width

        for _ in range(10):
            target_area = area * torch.empty(1).uniform_(scale[0], scale[1]).item()
            log_ratio = torch.log(torch.tensor(ratio))
            aspect_ratio = torch.exp(
                torch.empty(1).uniform_(log_ratio[0], log_ratio[1])
            ).item()

            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))

            if 0 < w <= width and 0 < h <= height:
                i = torch.randint(0, height - h + 1, size=(1,)).item()
                j = torch.randint(0, width - w + 1, size=(1,)).item()
                return i, j, h, w

        # Fallback to central crop
        in_ratio = float(width) / float(height)
        if in_ratio < min(ratio):
            w = width
            h = int(round(w / min(ratio)))
        elif in_ratio > max(ratio):
            h = height
            w = int(round(h * max(ratio)))
        else:  # whole image
            w = width
            h = height
        i = (height - h) // 2
        j = (width - w) // 2
        return i, j, h, w


    def forward(self, img, mask):
        """
        Args:
            img (PIL Image or Tensor): Image to be cropped and resized.

        Returns:
            PIL Image or Tensor: Randomly cropped and resized image.
        """
        i, j, h, w = self.get_params(img, self.scale, self.ratio)
        return F.resized_crop(img, i, j, h, w, self.size, self.interpolation), \
                F.resized_crop(mask, i, j, h, w, self.size, self.interpolation)


    def __repr__(self) -> str:
        interpolate_str = self.interpolation.value
        format_string = self.__class__.__name__ + f"(size={self.size}"
        format_string += f", scale={tuple(round(s, 4) for s in self.scale)}"
        format_string += f", ratio={tuple(round(r, 4) for r in self.ratio)}"
        format_string += f", interpolation={interpolate_str}"
        return format_string

