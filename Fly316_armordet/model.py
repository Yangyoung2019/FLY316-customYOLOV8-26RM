"""Whole-board proposal detector and shared crop reader for Fly316_armordet."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import C2f, Conv, SPPF

from .config import COLORS, CORNER_NAMES, DEFAULT_WEIGHTS, FORMAT, INPUT_SIDE, LEGACY_FORMAT, PATTERN_MARGIN
from .reader import PATCH_H, PATCH_W, BoardReader, lamp_features, pixel_grid

INPUT_MULTIPLE = 16
CANDIDATES = 16


class Backbone(nn.Module):
    """Lightweight P2/P3/P4 feature stages."""

    def __init__(self):
        super().__init__()
        self.p2 = nn.Sequential(Conv(3, 12, 3, 2), Conv(12, 24, 3, 2), C2f(24, 24, shortcut=True))
        self.p3 = nn.Sequential(Conv(24, 32, 3, 2), C2f(32, 32, shortcut=True))
        self.p4 = nn.Sequential(Conv(32, 64, 3, 2), C2f(64, 64, shortcut=True), SPPF(64, 64))



class BoardDetector(Backbone):
    """Stride-8 grid of whole-board centres and sizes, independent of corner peaks."""

    stride = 8

    def __init__(self):
        super().__init__()
        self.proposal = nn.Sequential(Conv(32 + 64, 64, 3), C2f(64, 64, shortcut=True),
                                      nn.Conv2d(64, 5, 1))
        with torch.no_grad():
            self.proposal[-1].bias[0] = -4

    def forward(self, images):
        p3 = self.p3(self.p2(images))
        context = F.interpolate(self.p4(p3), scale_factor=2)
        return self.proposal(torch.cat((p3, context), 1)).permute(0, 2, 3, 1)

    def proposals(self, pred):
        """Select windows by proposal score. Only the reader decides validity."""
        cells = pred.flatten(1, 2)
        width = pred.shape[2]
        # Blank padding often produces near-identical scores. Break local
        # ties on a repeating 3x3 grid and global ties by position, so the
        # PyTorch and ONNX TopK implementations see unique keys. This only
        # affects proposal ranking, never training logits or output column 8.
        index = torch.arange(cells.shape[1], device=pred.device)
        local_order = ((index // width) % 3 * 3 + (index % width) % 3).view(1, -1, width)
        scores = (pred[..., 0].float() * 1024).round() * 9 + local_order
        peaks = F.max_pool2d(scores[:, None], 3, stride=1, padding=1)[:, 0]
        rank = torch.where(scores == peaks, scores, scores - 1e7)
        keys = rank.flatten(1).long() * cells.shape[1] - index
        ids = keys.topk(CANDIDATES).indices
        offsets = cells[..., 1:].gather(1, ids[..., None].expand(-1, -1, 4))
        cell = torch.stack((ids % width, ids // width), -1) + .5
        center = (cell + offsets[..., :2]) * self.stride
        size = offsets[..., 2:].clamp(-3, 3).exp() * (4 * self.stride)
        return torch.stack((center - size * .5, center + size * .5), 2)


class Fly316Armordet(nn.Module):
    """Propose whole boards, then share one unrectified crop across all heads."""

    def __init__(self, side=INPUT_SIDE, *, pattern_margin=PATTERN_MARGIN, contrast=True):
        super().__init__()
        if side < 64 or side % INPUT_MULTIPLE:
            raise ValueError("side must be >=64 and divisible by 16")
        if not math.isfinite(pattern_margin) or pattern_margin < 0:
            raise ValueError("pattern_margin must be finite and nonnegative")
        self.side = side
        self.pattern_margin = float(pattern_margin)
        self.detector = BoardDetector()
        self.reader = BoardReader(contrast=contrast)
        self.color = nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 4))
        self.register_buffer("margin", torch.tensor([.18, self.pattern_margin]), persistent=False)
        self.register_buffer("patch_grid", pixel_grid(PATCH_H, PATCH_W).reshape(-1, 2), persistent=False)
        self.register_buffer("along", torch.linspace(.2, .8, 16).view(16, 1, 1), persistent=False)
        self.register_buffer("across", torch.linspace(-1, 1, 11).view(11, 1), persistent=False)

    def window(self, points):
        """Top-left and extent for an axis-aligned crop from a box or four tips."""
        lo, hi = points.amin(-2), points.amax(-2)
        size = (hi - lo).clamp_min(1.)
        pad = size * self.margin
        return lo - pad, size + 2 * pad

    def _sample(self, images, grid):
        samples = F.grid_sample(images, grid * (2 / self.side) - 1, align_corners=False)
        return samples.transpose(1, 2).reshape(-1, 3, grid.shape[2])

    def board_patches(self, images, points):
        origin, size = self.window(points)
        grid = origin.unsqueeze(-2) + size.unsqueeze(-2) * self.patch_grid
        return self._sample(images, grid).reshape(-1, 3, PATCH_H, PATCH_W)

    def lamp_patches(self, images, corners):
        """Sample each lamp along its own normal, covering inner and outer halos."""
        lt, lb, rb, rt = corners.unbind(-2)
        top = torch.stack((lt, rt), -2)
        delta = torch.stack((lb, rb), -2) - top
        length = delta.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        dx, dy = delta.unbind(-1)
        normal = torch.stack((dy, -dx), -1) / length
        # Limit the footprint on oblique boards so we avoid the central pattern.
        gap = torch.minimum((rt - lt).norm(dim=-1), (rb - lb).norm(dim=-1))
        radius = torch.minimum((length * .20).clamp_min(2.), gap[..., None, None] * .18)
        line = top[..., None, None, :] + self.along * delta[..., None, None, :]
        grid = line + self.across * (normal * radius)[..., None, None, :]
        return self._sample(images, grid.flatten(2, 4)).reshape(-1, 3, 2, 16, 11)

    def forward(self, images):
        """Column 8 is the raw whole-board logit, independent of the pattern ID."""
        return self.forward_with_boxes(images)[0]

    def forward_with_boxes(self, images):
        """Also return the original proposal windows for debugging / previews."""
        if not torch.jit.is_tracing() and images.shape[1:] != (3, self.side, self.side):
            raise ValueError(f"expected RGB input [B,3,{self.side},{self.side}]")
        boxes = self.detector.proposals(self.detector(images))
        patches = self.board_patches(images, boxes)
        validity, layout, local, context = self.reader(patches)
        xy, _ = self.reader.locate(local, context)
        origin, size = self.window(boxes)
        corners = origin.unsqueeze(2) + size.unsqueeze(2) * xy.reshape(-1, CANDIDATES, 4, 2)
        digit = self.reader.pattern(layout)
        color = self.color(lamp_features(self.lamp_patches(images, corners)))
        rows = torch.cat((corners.reshape(-1, 8), validity[:, None], color.sigmoid(),
                          digit.sigmoid()), 1).reshape(-1, CANDIDATES, 21)
        return rows, boxes


def load_model(weights=DEFAULT_WEIGHTS, device="cpu", *, side=None, pattern_margin=None):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if (not isinstance(state, dict) or state.get("format") not in (LEGACY_FORMAT, FORMAT) or
            tuple(state.get("colors", ())) != COLORS or tuple(state.get("corners", ())) != CORNER_NAMES):
        raise ValueError(f"expected {FORMAT} checkpoint with matching colors and corner order")
    if pattern_margin is None:
        pattern_margin = state.get("pattern_margin", 0.0)
    side = state["side"] if side is None else side
    # Early checkpoints used RGB only and had no contrast metadata.
    contrast = state.get("symbol_contrast", state["model"]["reader.local.0.conv.weight"].size(1) == 4)
    model = Fly316Armordet(side, pattern_margin=pattern_margin, contrast=contrast)
    model.load_state_dict(state["model"])
    return model.to(device, memory_format=torch.channels_last).eval()
