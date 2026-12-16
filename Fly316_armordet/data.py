"""RGB photographs and ten-column labels for light board recognition."""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .annotations import read_boards
from .fly316 import BoardIndex, resolve_data


@dataclass(frozen=True)
class Letterbox:
    size: tuple[int, int]
    scale: tuple[float, float]
    pad: tuple[int, int]

    def to_input(self, xy):
        if not xy.is_floating_point():
            xy = xy.float()
        return xy * xy.new_tensor(self.scale) + xy.new_tensor(self.pad)

    def to_original(self, xy):
        if not xy.is_floating_point():
            xy = xy.float()
        return (xy - xy.new_tensor(self.pad)) / xy.new_tensor(self.scale)


def letterbox(photo, side):
    """Return RGB uint8 CHW and a pixel transform that includes resize rounding."""
    if side < 1:
        raise ValueError("side must be positive")
    width, height = photo.size
    ratio = side / max(width, height)
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    pad = ((side - w) // 2, (side - h) // 2)
    canvas = Image.new("RGB", (side, side), (114, 114, 114))
    rgb = photo if photo.mode == "RGB" else photo.convert("RGB")
    canvas.paste(rgb.resize((w, h), Image.Resampling.BILINEAR), pad)
    pixels = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8)
    transform = Letterbox(photo.size, (w / width, h / height), pad)
    return pixels.reshape(side, side, 3).permute(2, 0, 1).contiguous(), transform


def _paired_paths(root, split):
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    paths = sorted(image_dir.glob("*.jpg"))
    expected = {label_dir / (p.stem + ".txt") for p in paths}
    actual = set(label_dir.glob("*.txt"))
    if expected != actual:
        bad = min(expected ^ actual)
        problem = "missing label" if bad in expected else "label without a matching image"
        raise ValueError(f"{bad}: {problem}")
    return paths, label_dir


class BoardPhotos(Dataset):
    """Keep all targets, including empty images, and optionally cache resized samples."""

    def __init__(self, root, split, side, cache=False, limit=None):
        root = resolve_data(root)
        if isinstance(root, BoardIndex):
            self.paths = [root.folder / name for name in root.splits[split]]
            self.label_dir = root.folder
        else:
            self.paths, self.label_dir = _paired_paths(root, split)
        if not self.paths:
            raise ValueError(f"No photos in {split}")
        if limit is not None:
            if not 1 <= limit <= len(self.paths):
                raise ValueError(f"{split} limit must be in 1..{len(self.paths)}")
            self.paths = self.paths[:limit]
        self.side = side
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        if self.cache is not None and path in self.cache:
            return self.cache[path]
        with Image.open(path) as photo:
            image, transform = letterbox(photo, self.side)
        labels = read_boards(self.label_dir / (path.stem + ".txt"), transform.size)
        points = labels[:, :8].reshape(-1, 4, 2)
        labels[:, :8] = transform.to_input(points).flatten(1)
        sample = (image, labels, transform)
        if self.cache is not None:
            self.cache[path] = sample
        return sample


def collate(samples):
    """Stack same-size images and preserve each image's variable number of boards."""
    images, labels, transforms = zip(*samples)
    return torch.stack(images), labels, transforms
