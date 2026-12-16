"""Render side-by-side labels and decoded predictions in original pixels."""
import json
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from .config import COLOR_NAMES
from .metrics import GeometryMetrics, decode
from .reader import symbol_contrast


BG, PANEL, TEXT, MUTED = "#0b131e", "#182536", "#f9fafc", "#b3c5d7"
TRUTH, PRED = "#ffca66", "#40ebcb"
WIDTH = 840


@lru_cache(None)
def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow 10.0
            return ImageFont.load_default()


def _zoom(photo, objects, size):
    """Use one common crop for both columns, including unmatched detections."""
    points = [pt for obj in objects if obj for pt in obj["corners"]]
    if not points:
        return 0, 0, *photo.size
    xs, ys = zip(*points)
    scale = max((max(xs) - min(xs)) / size[0], (max(ys) - min(ys)) / size[1], 0.12)
    box = []
    for values, length, limit in zip((xs, ys), size, photo.size):
        span = min(limit, round(length * scale * 1.65))
        start = max(0, min(limit - span, round((min(values) + max(values) - span) / 2)))
        box.append((start, start + span))
    return box[0][0], box[1][0], box[0][1], box[1][1]


def _view(photo, box, size, objects, color):
    """Draw after resizing so that even small panels get legible outlines."""
    x0, y0, x1, y1 = box
    scale = min(size[0] / (x1 - x0), size[1] / (y1 - y0))
    w, h = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    dx, dy = (size[0] - w) // 2, (size[1] - h) // 2
    image = Image.new("RGB", size, BG)
    image.paste(photo.crop(box).resize((w, h), Image.Resampling.LANCZOS), (dx, dy))
    draw = ImageDraw.Draw(image)
    for index, obj in enumerate(objects, 1):
        if not obj:
            continue
        corners = [(dx + (x - x0) * scale, dy + (y - y0) * scale) for x, y in obj["corners"]]
        draw.line(corners + corners[:1], fill=color, width=2)
        for x, y in corners:
            draw.ellipse((x-3, y-3, x+3, y+3), fill=color, outline=BG)
        if len(objects) > 1:
            x, y = corners[0]
            draw.text((min(x, w + dx - 22), max(1, y-22)), str(index), fill=color,
                      stroke_width=2, stroke_fill=BG, font=_font(16))
    return image


def _patch_images(patches, size=(128, 160)):
    for patch in patches.mul(255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu():
        yield Image.fromarray(patch.numpy()).resize(size, Image.Resampling.NEAREST)


def _samples(model, images, coords, boxes=None):
    """Show actual reader inputs, mapping signed contrast to gray for inspection."""
    if not len(coords):
        return
    corners = coords[None].to(images.device)
    left, right = model.lamp_patches(images, corners).unbind(2)
    regions = corners if boxes is None else boxes[None].to(images.device)
    boards = model.board_patches(images, regions)
    if model.reader.contrast:
        gray = (symbol_contrast(boards) + 1) * .5
        detail = _patch_images(gray.expand(-1, 3, -1, -1), (128, 107))
    for a, b, board in zip(_patch_images(left, (62, 160)), _patch_images(right, (62, 160)),
                           _patch_images(boards, (128, 107)), strict=True):
        lamps = Image.new("RGB", (128, 160), BG)
        lamps.paste(a)
        lamps.paste(b, (66, 0))
        patch = Image.new("RGB", (128, 160), BG)
        patch.paste(board, (0, 26))
        if model.reader.contrast:
            feature = Image.new("RGB", (128, 160), BG)
            feature.paste(next(detail), (0, 26))
            yield lamps, patch, feature
        else:
            yield lamps, patch


def _tile(photo, name, pairs, crops=None, margin=0, *, contrast=False):
    """Each row represents a geometry match, a miss or an extra prediction."""
    detail = crops is not None
    view_size = (674 if contrast else 536, 288) if detail else (396, 216)
    width = 2 * view_size[0] + 48
    start = 80 + view_size[1] + 14
    step = 240 if detail else 32
    tile = Image.new("RGB", (width, start + 18 + max(len(pairs), 1) * step), PANEL)
    draw = ImageDraw.Draw(tile)
    draw.text((16, 10), name, fill=TEXT, font=_font(22))
    if detail:
        note = "Left / right lamp samples include both edges     Board shown at original angle"
        draw.text((width-16, 14), note, fill=MUTED,
                  font=_font(17), anchor="ra")
    box = (0, 0, *photo.size) if detail else _zoom(photo, [obj for pair in pairs for obj in pair], view_size)
    for col, (color, title) in enumerate(((TRUTH, "GROUND TRUTH"), (PRED, "PREDICTION"))):
        x = 16 + col * (view_size[0] + 16)
        objects = [p[col] for p in pairs]
        draw.text((x, 49), title, fill=color, font=_font(18))
        tile.paste(_view(photo, box, view_size, objects, color), (x, 80))
        for i, obj in enumerate(objects or [None]):
            y = start + i * step
            prefix = f"{i+1}    " if len(objects) > 1 else ""
            if not obj:
                message = ("Missed" if col else "No matching label") if pairs else "None"
                draw.text((x, y), prefix + message, fill=MUTED, font=_font(19))
                continue
            c = obj["color"]
            label = f"Pattern {obj['pattern']}    {COLOR_NAMES[c]} ({c})"
            draw.text((x, y), prefix + label, fill=TEXT, font=_font(19))
            if col:
                draw.text((x+view_size[0], y), f"score {obj['score']:.2f}", anchor="ra", fill=PRED, font=_font(19))
            if detail:
                zoom = _zoom(photo, pairs[i], (260, 160))
                closeup = _view(photo, zoom, (260, 160), [obj], color)
                strips, pattern, *features = crops[i, col]
                panels = [(0, closeup, "Corner detail"),
                          (270, strips, "Lamp L / R"),
                          (408, pattern, "Whole board")]
                if features:
                    panels.append((546, features[0], "Contrast"))
                for dx, patch, caption in panels:
                    tile.paste(patch, (x+dx, y+32))
                    draw.text((x+dx+patch.width//2, y+198), caption, fill=MUTED, font=_font(15), anchor="ma")
    return tile


def _sheet(tiles, output, first, total, conf):
    """Limit each contact sheet to eight images to keep the text readable."""
    cols = min(len(tiles), 2)
    height = max(t.height for t in tiles) + 16
    sheet = Image.new("RGB", (16 + (WIDTH+16)*cols, 72 + height*((len(tiles)+1)//2)), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 18), f"FLY316   /   {first + 1}–{first + len(tiles)} of {total}", font=_font(26), fill=TEXT)
    draw.text((sheet.width-16, 22), f"Score >= {conf:g}      Box IoU >= 0.5",
              font=_font(20), fill=MUTED, anchor="ra")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (16+(i % cols)*(WIDTH+16), 72+(i // cols)*height))
    overview = output / ("overview.jpg" if first == 0 else f"overview_{first//8+1:02d}.jpg")
    sheet.save(overview, quality=95)


@torch.inference_mode()
def save_previews(model, dataset, output, count=6, conf=0.45):
    """Preview the first samples in split order. Never select images by outcome."""
    if count < 1 or not len(dataset) or not 0 <= conf <= 1:
        raise ValueError("need images, count >= 1 and confidence in [0,1]")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model.eval()
    device = next(model.parameters()).device
    tiles, records = [], []
    total = min(len(dataset), count)
    for index in range(total):
        path = dataset.paths[index]
        image, labels, transform = dataset[index]
        x = image[None].to(device, dtype=torch.float32) / 255
        raw, boxes = model.forward_with_boxes(x)
        rows, indices = decode(raw[0].cpu(), transform, conf, return_indices=True)
        proposal_boxes = boxes[0].cpu()[indices]
        pred_xy = rows[:, :8].reshape(-1, 4, 2)
        true_xy = transform.to_original(labels[:, :8].reshape(-1, 4, 2))
        truth = [dict(corners=pt.tolist(), pattern=int(row[8]), color=int(row[9]))
                 for pt, row in zip(true_xy, labels)]
        pred = [dict(corners=pt.tolist(), pattern=int(row[13:].argmax()), color=int(row[9:13].argmax()),
                     score=float(row[8].sigmoid())) for pt, row in zip(pred_xy, rows)]
        matches = {j: i for i, j in GeometryMetrics().update(pred_xy, true_xy)}
        pred_ids = [matches.get(j) for j in range(len(truth))]
        pred_ids.extend(i for i in range(len(pred)) if i not in matches.values())
        pairs = [(truth[j] if j < len(truth) else None, pred[i] if i is not None else None)
                 for j, i in enumerate(pred_ids)]
        records.append({"image": path.name, "pairs": [dict(truth=t, prediction=p) for t, p in pairs]})
        keys = [(i, col) for i, pair in enumerate(pairs) for col, obj in enumerate(pair) if obj]
        coords = torch.tensor([pairs[i][col]["corners"] for i, col in keys]).reshape(-1, 4, 2)
        coords = transform.to_input(coords)
        regions = None
        if proposal_boxes is not None and keys:
            # Use the actual detector window, not a reconstruction from refined tips.
            regions = torch.stack((coords.amin(1), coords.amax(1)), 1)
            for k, (i, col) in enumerate(keys):
                if col:
                    regions[k] = proposal_boxes[pred_ids[i]]
        crops = dict(zip(keys, _samples(model, x, coords, regions), strict=True))
        with Image.open(path) as photo:
            tiles.append(_tile(photo, path.name, pairs))
            detail = _tile(photo, path.name, pairs, crops, model.pattern_margin,
                           contrast=model.reader.contrast)
            detail.save(output / f"{path.stem}.jpg", quality=95)

        if len(tiles) == 8 or index + 1 == total:
            _sheet(tiles, output, index + 1 - len(tiles), total, conf)
            tiles.clear()

    report = {"conf": conf, "pattern_margin": model.pattern_margin, "images": records}
    (output / "previews.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output / "overview.jpg"
