"""Train Fly316_armordet from scratch or fine-tune a saved checkpoint."""
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .config import COLORS, CORNER_NAMES, FORMAT, INPUT_SIDE, PATTERN_MARGIN
from .data import BoardPhotos, collate
from .fly316 import BoardIndex, resolve_data
from .loss import board_loss
from .metrics import evaluate
from .model import Fly316Armordet, load_model


def _initialize(side, pattern_margin, weights):
    if weights is None:
        return Fly316Armordet(side, pattern_margin=pattern_margin), "scratch"
    source = load_model(weights, side=side, pattern_margin=pattern_margin)
    if not source.reader.contrast:
        # The contrast feature starts with zero contribution, leaving every
        # RGB response intact until fine-tuning learns how to use it.
        model = Fly316Armordet(side, pattern_margin=pattern_margin)
        state = source.state_dict()
        key = "reader.local.0.conv.weight"
        state[key] = F.pad(state[key], (0, 0, 0, 0, 0, 1))
        model.load_state_dict(state)
        print("RGB checkpoint: added a zero-initialized contrast channel.", flush=True)
        return model, "weights"
    return source, "weights"


def _augment(images, labels):
    """Rotate/shear real views with their labels, preserving complete boards."""
    n, _, h, w = images.shape
    rows = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True).to(images.device)
    points = rows[..., :8].unflatten(-1, (4, 2))
    valid = (points.amax(2) > points.amin(2)).all(-1)
    angle, shear = images.new_empty(2, n).uniform_(-1, 1)
    angle = angle * .21
    c, s = angle.cos(), angle.sin()
    shear = shear * .10
    # Rotate after x-shear. The transform has determinant 1, so its inverse
    # for grid_sample is just the adjugate. Pixel centres use align_corners=False.
    b, d = c * shear - s, s * shear + c
    matrix = torch.stack((c, b, s, d), 1).reshape(n, 2, 2)
    center = images.new_tensor([w / 2, h / 2])
    mapped = (points - center) @ matrix[:, None].transpose(-1, -2) + center
    clipped = (((mapped < 0) | (mapped > 2 * center)).any((2, 3)) & valid).any(1)
    use = (~clipped & (torch.rand(n, device=images.device) < .5))
    points.copy_(torch.where(use[:, None, None, None], mapped, points))
    zero = torch.zeros_like(c)
    inverse = torch.stack((d, -b, zero, -s, c, zero), 1).reshape(n, 2, 3)
    rotated = images[use]
    if len(rotated):
        grid = F.affine_grid(inverse[use], rotated.shape, align_corners=False)
        images[use] = F.grid_sample(rotated - 114/255, grid, align_corners=False) + 114/255

    # Short horizontal/vertical motion trails with no label displacement.
    blur = torch.rand(n, device=images.device)
    for mask, kernel in ((blur < .12, (1, 5)), ((blur >= .12) & (blur < .20), (3, 1))):
        images[mask] = F.avg_pool2d(images[mask], kernel, stride=1,
                                     padding=(kernel[0]//2, kernel[1]//2), count_include_pad=False)
    gain = images.new_empty(n, 1, 1, 1).uniform_(.75, 1.25)
    return (images * gain).clamp_(0, 1), [row[:len(old)] for row, old in zip(rows, labels)]


def train(data, output, device="cpu", epochs=12, side=INPUT_SIDE, batch_size=1, seed=42,
          cache=False, scratch=False, weights=None, *, train_limit=None, val_limit=None, workers=0,
          pattern_margin=PATTERN_MARGIN, patience=0):
    """Select the checkpoint by validation loss and evaluate its decoded detections."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output}: choose a new training directory")
    if epochs < 1 or batch_size < 1 or workers < 0:
        raise ValueError("epochs >= 1, batch >= 1 and workers >= 0 required")
    if patience < 0:
        raise ValueError("patience must be nonnegative")
    if scratch and weights is not None:
        raise ValueError("choose either scratch training or initial weights")
    if workers and cache:
        raise ValueError("use --cache with --workers 0 to avoid duplicated memory caches")
    torch.manual_seed(seed)
    scratch = weights is None
    model, initialization = _initialize(side, pattern_margin, weights)
    model.to(device, memory_format=torch.channels_last)
    data = resolve_data(data)
    train_set = BoardPhotos(data, "train", model.side, cache, train_limit)
    val_set = BoardPhotos(data, "val", model.side, cache, val_limit)
    for name, dataset in (("train", train_set), ("val", val_set)):
        if not any((dataset.label_dir / p.with_suffix(".txt").name).read_text().strip()
                   for p in dataset.paths):
            raise ValueError(f"{name}: no annotated boards")
        print(f"{name}: {len(dataset)} images", flush=True)
    loader = dict(batch_size=batch_size, collate_fn=collate, num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=device == "cuda")
    training = DataLoader(train_set, shuffle=True, **loader)
    validation = DataLoader(val_set, **loader)
    optimizer = torch.optim.AdamW([
        {"params": [p for block in (model.detector.p2, model.detector.p3, model.detector.p4)
                    for p in block.parameters()], "lr": .003 if scratch else .00045},
        {"params": model.detector.proposal.parameters(), "lr": .003 if scratch else .00045},
        {"params": model.reader.parameters(), "lr": .002 if scratch else .0008},
        {"params": model.color.parameters(), "lr": .006 if scratch else .001},
    ], weight_decay=0.001)
    metadata = dict(format=FORMAT, colors=COLORS, corners=CORNER_NAMES, scratch=scratch,
                    symbol_contrast=model.reader.contrast,
                    pattern_margin=model.pattern_margin, initialization=initialization)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    best_loss, best_epoch = float("inf"), 0
    output.mkdir(parents=True, exist_ok=False)
    if isinstance(data, BoardIndex):
        data.save(output / "splits.json")
    for name, dataset in (("train", train_set), ("val", val_set)):
        (output / f"{name}.txt").write_text("".join(path.name + "\n" for path in dataset.paths))
    with (output / "results.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "train_loss", "val_loss"])
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.0
            for images, labels, _ in training:
                x = images.to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255
                x, labels = _augment(x, labels)
                optimizer.zero_grad(set_to_none=True)
                loss = board_loss(model, x, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                optimizer.step()
                total += loss.item() * len(x)
            scheduler.step()
            model.eval()
            with torch.inference_mode():
                val = 0.0
                for images, labels, _ in validation:
                    x = images.to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255
                    loss = board_loss(model, x, labels)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"non-finite validation loss at epoch {epoch}")
                    val += loss.item() * len(x)
            avg, val = total / len(train_set), val / len(val_set)
            log.writerow([epoch, avg, val])
            stream.flush()
            print(f"epoch {epoch}/{epochs}  train {avg:.5f}  val {val:.5f}", flush=True)
            if val < best_loss:
                best_loss, best_epoch = val, epoch
                temporary = output / "best.pt.tmp"
                torch.save(dict(**metadata, side=train_set.side, epoch=epoch, model=model.state_dict(),
                                seed=seed, epochs=epochs, batch_size=batch_size, patience=patience), temporary)
                temporary.replace(output / "best.pt")
            elif patience and epoch - best_epoch >= patience:
                print(f"Stopping at epoch {epoch}, lowest validation loss at epoch {best_epoch}", flush=True)
                break
    if not (output / "best.pt").exists():
        raise RuntimeError("no finite validation loss")
    best = load_model(output / "best.pt", device)
    report = evaluate(best, data, "val", batch_size, limit=val_limit, workers=workers)
    (output / "val.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
