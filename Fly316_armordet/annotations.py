"""Validate ordered light board labels and convert paired JPG/JSON captures to TXT."""
import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path

import torch
from PIL import Image


def validate_corners(points):
    """Check convexity, winding and the starting corner of an upright board."""
    # A convex board in LT, LB, RB, RT order has four negative turns (y points down).
    for i in range(4):
        a, b, c = (points[(i + j) % 4] for j in range(3))
        turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if turn >= 0:
            raise ValueError("expected a convex board in LT, LB, RB, RT order")

    # Pick the cyclic order whose average horizontal and vertical edges
    # best align with right and down. Individual corner heights may overlap.
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = points
    right = (x2 + x3 - x0 - x1, y2 + y3 - y0 - y1)
    down = (x1 + x2 - x0 - x3, y1 + y2 - y0 - y3)
    if right[0] + down[1] <= abs(right[1] - down[0]):
        raise ValueError("expected an upright board starting at LT (LT, LB, RB, RT)")


def validate_classes(digit, color):
    if (isinstance(digit, bool) or digit not in range(8) or
            isinstance(color, bool) or color not in range(4)):
        raise ValueError("expected integer digit 0..7 and color 0..3")


def read_boards(path, size):
    """Read [N,10] rows of LT, LB, RB, RT in original pixels, digit and color."""
    boards = []
    width, height = size
    for line, row in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not row.strip():
            continue
        where = f"{path}:{line}"
        try:
            fields = [float(value) for value in row.split()]
        except ValueError as exc:
            raise ValueError(f"{where}: expected numeric board labels") from exc
        if len(fields) != 10 or not all(map(math.isfinite, fields)):
            raise ValueError(f"{where}: expected 10 finite fields (8 coordinates, digit, color)")
        if not all(0 <= value <= 1 for value in fields[:8]):
            raise ValueError(f"{where}: expected normalized coordinates in [0,1]")
        points = [(fields[i] * width, fields[i + 1] * height) for i in range(0, 8, 2)]
        try:
            validate_corners(points)
            validate_classes(*fields[8:])
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        boards.append([v for point in points for v in point] + fields[8:])
    return torch.tensor(boards, dtype=torch.float32).reshape(-1, 10)


def make_row(obj, width, height):
    """Serialize a visible board in pixel coordinates as eight normalized coordinates and both IDs."""
    points = obj["corners"]
    if len(points) != 4 or obj.get("visibility", [2] * 4) != [2] * 4:
        raise ValueError("expected four visible board corners (LT, LB, RB, RT)")
    if not all(0 <= a < width and 0 <= b < height for a, b in points):
        raise ValueError("corner outside image")
    validate_corners(points)
    digit, color = obj["digit"], obj["color"]
    validate_classes(digit, color)
    xy = " ".join(f"{px/width:.8g} {py/height:.8g}" for px, py in points)
    return f"{xy} {int(digit)} {int(color)}"


def convert(source, target, seed=42, *, test_only=False):
    """Split by capture sequence, keeping all photos from a sequence together."""
    source, target = Path(source), Path(target)
    images = sorted(source.rglob("*.jpg"))
    if {p.with_suffix(".json") for p in images} != set(source.rglob("*.json")):
        raise ValueError("each board photo must have one matching JSON")
    groups = {}
    for path in images:
        annotation = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        info = annotation["image"]
        group = (info["source"], info["sequence"])
        if not all(isinstance(s, str) and s.strip() for s in group):
            raise ValueError(f"{path}: source and sequence must be nonempty strings")
        with Image.open(path) as im:
            if im.size != (info["width"], info["height"]):
                raise ValueError(f"{path}: dimensions differ from annotation")
            im.verify()
        try:
            rows = [make_row(obj, info["width"], info["height"])
                    for obj in annotation["objects"]]
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{path}: {error}") from error
        groups.setdefault(group, []).append((path, rows))
    keys = sorted(groups)
    if not keys:
        raise ValueError("need at least one annotated photo")
    if not test_only and len(keys) < 2:
        raise ValueError("need at least two independent capture sequences")
    random.Random(seed).shuffle(keys)
    nval = min(len(keys) - 1, max(1, round(len(keys) * 0.2)))
    if target.exists():
        raise FileExistsError(f"{target}: choose a new output directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "dataset"
        manifest = []
        for index, group in enumerate(keys):
            split = "test" if test_only else ("val" if index < nval else "train")
            image_dir, label_dir = (staging / d / split for d in ["images", "labels"])
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for path, rows in groups[group]:
                rel = path.relative_to(source).as_posix()
                name = hashlib.sha256(rel.encode()).hexdigest()
                shutil.copyfile(path, image_dir / f"{name}.jpg")
                (label_dir / f"{name}.txt").write_text("".join(row + "\n" for row in rows))
                manifest.append(dict(input=rel, name=name, split=split, source=group[0], sequence=group[1]))
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        staging.rename(target)
    if test_only:
        print(f"{target}: {len(images)} test photos from {len(keys)} sequences")
    else:
        print(f"{target}: {len(images)} photos; {len(keys)-nval} training and {nval} validation sequences")


def add_arguments(parser):
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-only", action="store_true", help="put all independent photos in the test split")


def run(args):
    convert(args.source.resolve(), args.target.resolve(), args.seed, test_only=args.test_only)
