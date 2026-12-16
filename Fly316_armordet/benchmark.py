"""Single-image, synchronous latency on real RGB frames, excluding file I/O."""
from time import perf_counter

import torch
from PIL import Image

from .data import BoardPhotos, letterbox
from .metrics import decode
from .inference import load_runtime


def _summary(times):
    ms = torch.tensor(times, dtype=torch.float64) * 1000
    return {"mean_ms": ms.mean().item(), "p50_ms": ms.quantile(0.5).item(),
            "p95_ms": ms.quantile(0.95).item(), "fps": 1000 / ms.mean().item()}


@torch.inference_mode()
def benchmark(weights, data, split="val", device="cpu", conf=0.45, *, count=100, warmup=10):
    """Time one frame at a time. Model time includes any host/device transfers."""
    if count < 1 or warmup < 0:
        raise ValueError("count must be positive and warmup nonnegative")
    side, run, runtime = load_runtime(weights, device)
    photos = BoardPhotos(data, split, side, limit=count)
    forward, total = [], []
    for i in range(-warmup, count):
        with Image.open(photos.paths[i % count]) as photo:
            photo.load()
            start = perf_counter()
            image, transform = letterbox(photo, side)
            x = image[None].float() / 255
            ready = perf_counter()
            candidates = run(x)
            predicted = perf_counter()
            decode(candidates, transform, conf)
            end = perf_counter()
        if i >= 0:
            forward.append(predicted - ready)
            total.append(end - start)
    return {**runtime, "device": device, "threads": torch.get_num_threads(),
            "weights": str(weights), "split": split, "count": count, "warmup": warmup,
            "batch": 1, "side": side, "confidence": conf,
            "forward": _summary(forward), "rgb_to_detections": _summary(total)}
