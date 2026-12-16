"""Decode and evaluate jointly predicted light board corners, colours and patterns."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms

from .config import COLORS, CORNER_NAMES
from .data import BoardPhotos, collate
from .reader import PATCH_H, PATCH_W, pixel_grid, symbol_region


# Fixed reference window for all evaluations, independent of learned boxes,
# reader version and --pattern-margin. Use only the central symbol area.
_CENTER_GRID = symbol_region(pixel_grid(PATCH_H, PATCH_W).permute(2, 0, 1))
_CENTER_GRID = (_CENTER_GRID.reshape(2, -1).T - .5) * torch.tensor([1.36, 2.])
DARK_MEAN = 25
LOW_CONTRAST_SPAN = 40


def _lighting_groups(image, corners, transform=None):
    """Use ground truth so missed boards also contribute to each denominator."""
    if not len(corners):
        return []
    lo, hi = corners.amin(1), corners.amax(1)
    grid = (lo + hi)[:, None] / 2 + (hi - lo).clamp_min(1)[:, None] * _CENTER_GRID
    h, w = image.shape[-2:]
    if transform is not None:
        # Near the border, replicate actual image pixels instead of measuring
        # the letterbox's artificial gray bars or the zero padding beyond them.
        lower = grid.new_tensor(transform.pad) + .5
        upper = transform.to_input(grid.new_tensor(transform.size)) - .5
        grid = grid.clamp(min=lower, max=upper)
    grid = grid * grid.new_tensor([2 / w, 2 / h]) - 1
    sample = F.grid_sample(image[None].float(), grid[None], align_corners=False)
    gray = sample[0].round().mean(0)
    p10, p90 = gray.quantile(gray.new_tensor([.1, .9]), dim=1)
    dark = gray.mean(1) < DARK_MEAN
    low = p90 - p10 < LOW_CONTRAST_SPAN
    return [(d, l, d and l, not (d or l)) for d, l in zip(dark.tolist(), low.tolist())]


class LightingMetrics:
    """The first two groups overlap. The last two capture their intersection and complement."""

    def __init__(self):
        self.counts = {key: [0, 0, 0] for key in ("dark", "low_contrast", "both", "neither")}

    def update(self, groups, matched_digits):
        for j, flags in enumerate(groups):
            for active, counts in zip(flags, self.counts.values()):
                if active:
                    counts[0] += 1
                    counts[1] += j in matched_digits
                    counts[2] += matched_digits.get(j, False)

    def compute(self):
        result = {}
        for name, (total, matched, correct) in self.counts.items():
            result[name] = dict(labeled=total, matched=matched, missed=total - matched,
                                digit_correct=correct, digit_wrong=matched - correct,
                                recall=matched / total if total else None,
                                digit_accuracy=correct / matched if matched else None,
                                detected_and_digit_correct=correct / total if total else None)
        return {"dark_mean_below": DARK_MEAN, "low_contrast_p90_p10_below": LOW_CONTRAST_SPAN,
                "groups": result}


def _boxes(xy):
    return torch.cat((xy.amin(1), xy.amax(1)), 1)


def decode(candidates, transform, conf=0.45, *, return_indices=False):
    """Return [M,21] in original pixels, preserving the logit and both score vectors."""
    if candidates.ndim != 2 or candidates.shape[1] != 21:
        raise ValueError("expected [N,21] light board candidates")
    if not 0 <= conf <= 1:
        raise ValueError("confidence threshold must be in [0,1]")
    keep = torch.isfinite(candidates).all(1) & (candidates[:, 8].sigmoid() >= conf)
    if return_indices:
        source = keep.nonzero(as_tuple=True)[0]
    rows = candidates[keep]
    xy = transform.to_original(rows[:, :8].reshape(-1, 4, 2))
    keep = ((xy >= 0) & (xy <= xy.new_tensor(transform.size))).all((1, 2))
    edges = xy.roll(-1, 1) - xy
    turns = edges[..., 0] * edges[..., 1].roll(-1, 1) - edges[..., 1] * edges[..., 0].roll(-1, 1)
    keep &= (turns < 0).all(1)
    # Check the starting corner as well as the winding, just as in the labels.
    right, down = edges[:, 1] - edges[:, 3], edges[:, 0] - edges[:, 2]
    keep &= right[:, 0] + down[:, 1] > (right[:, 1] - down[:, 0]).abs()
    xy, rows = xy[keep], rows[keep]
    rows[:, :8] = xy.flatten(1)
    boxes = _boxes(xy)
    ids = nms(boxes, rows[:, 8], 0.5)
    ids = ids[boxes[ids, 1].argsort(stable=True)]
    ids = ids[boxes[ids, 0].argsort(stable=True)]
    if return_indices:
        return rows[ids], source[keep][ids]
    return rows[ids]


def as_dict(rows):
    """Describe decoded rows without applying another sigmoid to the class scores."""
    boards = []
    for row in rows:
        color = row[9:13].argmax().item()
        digit = row[13:21].argmax().item()
        boards.append({
            "corners": row[:8].reshape(4, 2).tolist(),
            "objectness_logit": row[8].item(), "page_confidence": row[8].sigmoid().item(),
            "color": color, "color_name": COLORS[color], "color_score": row[9 + color].item(),
            "digit": digit, "digit_score": row[13 + digit].item(),
            "candidate": row.tolist(),
        })
    return {"corner_order": list(CORNER_NAMES), "pages": boards}


def _board_pairs(pred, truth):
    """Greedily pair the highest box IoUs first, using each board at most once."""
    iou = box_iou(_boxes(pred), _boxes(truth))
    rows, cols = torch.where(iou >= 0.5)
    order = iou[rows, cols].argsort(descending=True, stable=True)
    used_pred, used_truth = set(), set()
    for i, j in zip(rows[order].tolist(), cols[order].tolist()):
        if i not in used_pred and j not in used_truth:
            used_pred.add(i)
            used_truth.add(j)
            yield i, j


class GeometryMetrics:
    """Accumulate board precision/recall, photo counts and matched corner errors."""

    def __init__(self):
        self.images = self.correct_counts = 0
        self.predicted = self.labeled = self.matched = 0
        self.errors = []

    @torch.no_grad()
    def update(self, pred, truth):
        """Add one photo and return the matched (prediction, truth) index pairs."""
        for boards in (pred, truth):
            if boards.ndim != 3 or boards.shape[1:] != (4, 2) or not torch.isfinite(boards).all():
                raise ValueError("expected finite board coordinates of shape [N, 4, 2]")
        pred, truth = pred.double(), truth.double()
        self.images += 1
        self.correct_counts += int(len(pred) == len(truth))
        self.predicted += len(pred)
        self.labeled += len(truth)
        pairs = list(_board_pairs(pred, truth))
        for i, j in pairs:
            self.matched += 1
            self.errors.extend((pred[i] - truth[j]).norm(dim=-1).tolist())
        return pairs

    def compute(self):
        """Return micro-averaged metrics. Undefined values become JSON null."""
        errors = torch.tensor(self.errors, dtype=torch.float64)
        worst_per_board = errors.view(-1, 4).amax(1)
        return {
            "images": self.images,
            "true_positives": self.matched,
            "false_positives": self.predicted - self.matched,
            "false_negatives": self.labeled - self.matched,
            "precision": self.matched / self.predicted if self.predicted else None,
            "recall": self.matched / self.labeled if self.labeled else None,
            "count_accuracy": self.correct_counts / self.images if self.images else None,
            "mean_corner_px": errors.mean().item() if self.errors else None,
            "p95_corner_px": errors.quantile(0.95).item() if self.errors else None,
            "p95_worst_corner_per_page_px": worst_per_board.quantile(0.95).item() if self.matched else None,
            "max_corner_px": errors.max().item() if self.errors else None,
            "matched_pages_over_5px": (worst_per_board > 5).sum().item(),
        }


@torch.inference_mode()
def evaluate(model, data, split="val", batch_size=1, conf=0.45, *, limit=None, workers=0):
    """Match by geometry first, then score the two attributes on the same pairs."""
    model.eval()
    device = next(model.parameters()).device
    dataset = BoardPhotos(data, split, model.side, limit=limit)
    metrics = GeometryMetrics()
    lighting = LightingMetrics()
    digit_correct = color_correct = both_correct = 0
    for images, labels, transforms in DataLoader(dataset, batch_size, collate_fn=collate, num_workers=workers):
        candidates = model(images.to(device, dtype=torch.float32) / 255).cpu()
        for image, raw, truth, transform in zip(images, candidates, labels, transforms, strict=True):
            rows = decode(raw, transform, conf)
            predicted_xy = rows[:, :8].reshape(-1, 4, 2)
            labeled_xy = truth[:, :8].reshape(-1, 4, 2)
            actual_xy = transform.to_original(labeled_xy)
            matched_digits = {}
            for i, j in metrics.update(predicted_xy, actual_xy):
                digit_ok = rows[i, 13:21].argmax().item() == truth[j, 8].item()
                matched_digits[j] = digit_ok
                color_ok = rows[i, 9:13].argmax().item() == truth[j, 9].item()
                digit_correct += digit_ok
                color_correct += color_ok
                both_correct += digit_ok and color_ok
            lighting.update(_lighting_groups(image, labeled_xy, transform), matched_digits)
    return {
        **metrics.compute(),
        "lighting": lighting.compute(),
        "digit_accuracy": digit_correct / metrics.matched if metrics.matched else None,
        "color_accuracy": color_correct / metrics.matched if metrics.matched else None,
        "both_accuracy": both_correct / metrics.matched if metrics.matched else None,
        "both_correct": both_correct,
        "end_to_end_accuracy": both_correct / metrics.labeled if metrics.labeled else None,
    }
