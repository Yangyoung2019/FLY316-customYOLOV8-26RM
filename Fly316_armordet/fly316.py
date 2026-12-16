"""Index paired FLY316 photos without modifying the source files."""
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .annotations import read_boards

SPLIT_SEED = 42
# In this release the tail consists of long, correlated video sequences.
VIDEO_START = 5636
CORNER_TOLERANCE = 0.003


@dataclass
class BoardIndex:
    folder: Path
    splits: dict[str, list[str]]
    excluded: dict[str, str]
    stats: dict

    def save(self, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        report = dict(video_start=VIDEO_START, corner_tolerance=CORNER_TOLERANCE,
                      seed=SPLIT_SEED, stats=self.stats, excluded=self.excluded, splits=self.splits)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")


def _group_photos(photos):
    """Link resized copies via matching pattern, color and eight normalized coordinates."""
    parent = {name: name for name in photos}

    def find(name):
        while name != parent[name]:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    by_class = defaultdict(list)
    video = None
    for name, rows in photos.items():
        stem = Path(name).stem
        if stem.isdigit() and int(stem) >= VIDEO_START:
            video = video or name
            parent[name] = video
            continue
        for row in rows:
            by_class[tuple(row[8:])].append((row[:8], name))
    for items in by_class.values():
        items.sort()
        for i, (xy, name) in enumerate(items):
            j = i + 1
            while j < len(items) and items[j][0][0] - xy[0] <= CORNER_TOLERANCE:
                other, filename = items[j]
                if all(abs(a - b) <= CORNER_TOLERANCE for a, b in zip(xy, other)):
                    parent[find(filename)] = find(name)
                j += 1
    groups = defaultdict(list)
    for name in photos:
        groups[find(name)].append(name)
    return list(groups.values())


def _split(photos):
    groups = _group_photos(photos)
    if len(groups) < 3:
        raise ValueError("need at least three independent groups for train/val/test")
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(groups)
    # Reserve oversized groups and singleton pattern classes for training.
    target = max(1, round(0.1 * len(photos)))
    counts = Counter(row[8] for rows in photos.values() for row in rows)
    splits = {"train": [], "val": [], "test": []}
    for group in groups:
        split = min(("val", "test"), key=lambda k: len(splits[k]))
        if (len(splits[split]) >= target or len(group) > target or
                any(counts[row[8]] == 1 for name in group for row in photos[name])):
            split = "train"
        splits[split].extend(group)
    if not all(splits.values()):
        raise ValueError("cannot split these groups, provide explicit images/labels splits")
    stats = {}
    for split, names in splits.items():
        rng.shuffle(names)  # Fixed prefixes for repeatable local runs.
        classes = [row[8:] for name in names for row in photos[name]]
        stats[split] = dict(images=len(names), objects=len(classes),
                            empty=sum(not photos[name] for name in names),
                            patterns=dict(sorted(Counter(int(p) for p, c in classes).items())),
                            colors=dict(sorted(Counter(int(c) for p, c in classes).items())))
    return splits, stats


def index_boards(source):
    """Check the flat directory once. Invalid geometry excludes the entire photo."""
    folder = Path(source)
    if (folder / "labelmaster").is_dir():
        folder = folder / "labelmaster"
    paths = sorted(folder.glob("*.jpg"))
    if not paths:
        raise ValueError(f"no FLY316 JPG photos in {folder}")
    labels = {p.with_suffix(".txt") for p in paths}
    mismatch = labels ^ set(folder.glob("*.txt"))
    if mismatch:
        raise ValueError(f"{min(mismatch)}: unpaired JPG/TXT")
    photos, excluded = {}, {}
    for path in paths:
        with Image.open(path) as photo:
            w, h = photo.size
        label = path.with_suffix(".txt")
        try:
            rows = read_boards(label, (w, h))
        except ValueError as error:
            excluded[path.name] = str(error).removeprefix(str(label) + ":")
            continue
        rows[:, :8] /= rows.new_tensor([w, h] * 4)
        photos[path.name] = rows.tolist()
    splits, stats = _split(photos)
    print(f"FLY316: {len(paths)} pairs, {len(excluded)} excluded, "
          + ", ".join(f"{k}={len(v)}" for k, v in splits.items()), flush=True)
    return BoardIndex(folder, splits, excluded, stats)


def resolve_data(source):
    """Also accept the original images/{split}, labels/{split} layout."""
    if isinstance(source, BoardIndex):
        return source
    path = Path(source)
    return path if (path / "images").is_dir() else index_boards(path)
