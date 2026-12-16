"""Reads a single axis-aligned RGB crop per candidate. No homography."""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Conv

PATCH_H, PATCH_W = 40, 48
HEAT_H, HEAT_W = PATCH_H // 2, PATCH_W // 2
NOISE_FLOOR = 6 / 255


def symbol_region(gray):
    """Measure the middle of a 40x48 crop, away from both bright lamp cores."""
    return gray[..., 6:34, 14:34]


def symbol_contrast(rgb):
    """An extra bounded, signed feature. Preserve the original RGB channels."""
    gray = rgb.mean(1, keepdim=True)
    middle = symbol_region(gray)
    mean = middle.mean((2, 3), keepdim=True)
    variance = (middle - mean).square().mean((2, 3), keepdim=True)
    # Use a noise floor instead of stretching a nearly flat region to full scale.
    scale = (variance + NOISE_FLOOR ** 2).sqrt()
    return ((gray - mean) / (2 * scale)).clamp(-1, 1)


def augment_illumination(rgb):
    """Dim a subset of board crops, keeping bright lamps and both class labels."""
    selected = torch.rand(len(rgb), device=rgb.device) < .3
    patches = rgb[selected]
    if not len(patches):
        return rgb
    gray = patches.mean(1, keepdim=True)
    middle = symbol_region(gray)
    # Don't erase fine strokes on boards that are already barely visible.
    strength = (middle.std((2, 3), correction=0, keepdim=True) * (255 / 14)).clamp_max(1)
    shadow = torch.empty_like(strength).uniform_(.35, .80) * strength
    light = patches.amax(1, keepdim=True)
    dim = patches * (1 - shadow * (1 - light.square()))
    veil = torch.rand_like(shadow) * .06
    noise = torch.randn_like(gray) * (1.5 / 255)
    result = rgb.clone()
    result[selected] = ((dim + veil + noise).clamp(0, 1) * 255).round() / 255
    return result


def pixel_grid(height, width):
    """Pixel centres in normalized (x, y) crop coordinates."""
    y, x = torch.meshgrid((torch.arange(height) + .5) / height,
                          (torch.arange(width) + .5) / width, indexing="ij")
    return torch.stack((x, y), -1)


class BoardReader(nn.Module):
    """Keep the spatial layout of both lamps and the middle for validity and ID."""

    def __init__(self, *, contrast=True):
        super().__init__()
        self.contrast = contrast
        self.local = nn.Sequential(Conv(4 if contrast else 3, 16, 3, 2), Conv(16, 24, 3))
        self.context = nn.Sequential(Conv(24, 32, 3, 2), Conv(32, 32, 3))
        self.layout = nn.Sequential(Conv(32, 48, 3, 2), Conv(48, 48, 3),
                                    nn.Flatten(), nn.Linear(48 * 5 * 6, 96), nn.SiLU())
        self.validity = nn.Linear(96, 1)
        self.pattern = nn.Sequential(nn.Dropout(.2), nn.Linear(96, 8))
        # Supply position as well as texture to distinguish near-identical lamp tips.
        self.corners = nn.Sequential(Conv(24 + 32 + 2, 24, 3), nn.Conv2d(24, 4, 1))
        self.register_buffer("grid", pixel_grid(HEAT_H, HEAT_W), persistent=False)

    def forward(self, rgb):
        if self.contrast:
            rgb = torch.cat((rgb, symbol_contrast(rgb)), 1)
        local = self.local(rgb)
        context = self.context(local)
        layout = self.layout(context)
        return self.validity(layout).squeeze(-1), layout, local, context

    def locate(self, local, context):
        grid = self.grid.permute(2, 0, 1).expand(local.shape[0], -1, -1, -1)
        heat = self.corners(torch.cat((local, F.interpolate(context, scale_factor=2), grid), dim=1))
        logits = heat.flatten(2)
        xy = logits.softmax(-1) @ self.grid.reshape(-1, 2)
        return xy, logits


def lamp_features(patches):
    """[N,3,2,16,11] -> five statistics per lamp, without mixing the two sides."""
    brightest = patches.amax(1, keepdim=True)
    chroma = brightest - patches.amin(1, keepdim=True)
    # A saturated white core carries almost no hue. Retain a small neutral
    # weight and raw intensity for genuinely gray boards. Ignore black padding.
    weight = brightest * (chroma.square() + .01)
    total = weight.sum((-2, -1)).clamp_min(1e-6)
    rgb = (patches * weight).sum((-2, -1)) / total
    saturation = (chroma * weight).sum((-2, -1)) / total
    brightness = brightest.mean((-2, -1))
    return torch.cat((rgb, saturation, brightness), 1).transpose(1, 2).flatten(1)
