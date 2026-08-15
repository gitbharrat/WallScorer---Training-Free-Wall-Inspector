"""Image loading, resizing and colour conversions."""

from pathlib import Path

import numpy as np
from PIL import Image

LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def to_float(array):
    """Convert an image array to float32 in [0, 1]."""
    data = np.asarray(array)
    if data.dtype == np.uint8:
        return data.astype(np.float32) / 255.0
    return np.clip(data.astype(np.float32), 0.0, 1.0)


def to_uint8(image):
    """Convert a float image in [0, 1] to uint8."""
    data = np.asarray(image)
    if data.dtype == np.uint8:
        return data
    return np.clip(np.rint(data * 255.0), 0, 255).astype(np.uint8)


def load_image(path):
    """Load an image from disk as float32 RGB in [0, 1]."""
    with Image.open(path) as handle:
        return to_float(np.asarray(handle.convert("RGB")))


def save_image(path, image):
    """Write an image to disk, creating parent folders as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(image)).save(target)


def to_gray(rgb):
    """Luminance of an RGB image."""
    data = np.asarray(rgb, dtype=np.float32)
    if data.ndim == 2:
        return data
    return (data[..., :3] * LUMA_WEIGHTS).sum(axis=-1)


def to_rgb(image):
    """Promote a grayscale image to three channels."""
    data = np.asarray(image, dtype=np.float32)
    if data.ndim == 3:
        return data
    return np.repeat(data[..., None], 3, axis=2)


def _resample(image, size, mode):
    """Resize through Pillow and return a float image."""
    picture = Image.fromarray(to_uint8(image))
    return to_float(np.asarray(picture.resize(size, mode)))


def resize_long_side(image, target):
    """Resize so the longest side equals ``target``, keeping the ratio."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if target <= 0 or longest == target:
        return np.asarray(image, dtype=np.float32)
    scale = target / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return _resample(image, size, Image.Resampling.BILINEAR)


def resize_mask(mask, shape):
    """Resize a boolean mask to ``shape`` without inventing new values."""
    height, width = shape[:2]
    if mask.shape[:2] == (height, width):
        return mask.astype(bool)
    nearest = Image.Resampling.NEAREST
    return _resample(mask.astype(np.float32), (width, height), nearest) > 0.5


def full_mask(shape):
    """A wall mask covering the whole frame."""
    return np.ones(shape[:2], dtype=bool)


def load_mask(path, shape):
    """Load a wall mask and fit it to ``shape``."""
    with Image.open(path) as handle:
        raw = np.asarray(handle.convert("L"))
    return resize_mask(raw > 127, shape)


def prepare(image, mask, long_side):
    """Bring an image and its wall mask to the analysis resolution."""
    rgb = resize_long_side(to_float(image), long_side)
    if mask is None:
        return rgb, full_mask(rgb.shape)
    return rgb, resize_mask(np.asarray(mask) > 0.5, rgb.shape)
