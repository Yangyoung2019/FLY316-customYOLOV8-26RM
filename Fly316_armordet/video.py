"""Compare original and YOLO video frames with one playback clock."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from .config import DEFAULT_WEIGHTS
from .data import letterbox
from .frame_source import FrameSource
from .inference import load_runtime
from .native_video import load_postprocessor, postprocess


WINDOW = "FLY316  |  Original + YOLO"
HEADER, FOOTER, GUTTER = 44, 42, 4
WHITE, MUTED, ACCENT = (248, 245, 238), (184, 172, 161), (171, 226, 94)


def _prepare(reader, index, side):
    """Read both streams at the same index, or prepare one input for the network."""
    pair = reader.read(index)
    if pair is None:
        return None
    original, annotated = pair
    if original.shape[1::-1] != reader.size:
        raise ValueError("frame dimensions changed during playback")
    if annotated is not None:
        return original, annotated, None, None
    photo = Image.fromarray(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    image, transform = letterbox(photo, side)
    return original, None, image, transform


def _writer(path, size, fps):
    if path.exists():
        raise FileExistsError(f"choose a new output path, {path} already exists")
    codec = {".avi": "MJPG", ".mp4": "mp4v"}.get(path.suffix.lower())
    if codec is None:
        raise ValueError("choose an .avi or .mp4 output file")
    if any(v % 2 for v in size):
        raise ValueError("video output requires even dimensions to avoid clipping the last row or column")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        raise OSError(f"cannot create {path} with codec {codec}")
    return writer


def _panel_size(size):
    w, h = size
    ratio = min(768 / w, 720 / h)
    return max(460, round(w * ratio)), max(1, round(h * ratio))


def _open_window(size):
    fonts = os.getenv("QT_QPA_FONTDIR")
    system_fonts = "/usr/share/fonts/truetype/dejavu"
    if fonts and not Path(fonts).is_dir() and Path(system_fonts).is_dir():
        os.environ["QT_QPA_FONTDIR"] = system_fonts
    w, h = _panel_size(size)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(WINDOW, 2 * w + GUTTER, h + HEADER + FOOTER)


def _comparison(original, marked, index, fps, paused):
    """Keep all playback controls outside the two video images."""
    w, h = _panel_size(original.shape[1::-1])
    canvas = np.empty((HEADER + h + FOOTER, 2 * w + GUTTER, 3), np.uint8)
    canvas[:] = (32, 26, 22)

    def label(text, x, y, color=WHITE, scale=.57):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    for offset, frame, name, color in ((0, original, "ORIGINAL", MUTED),
                                       (w + GUTTER, marked, "YOLO", ACCENT)):
        fh, fw = frame.shape[:2]
        scale = min(w / fw, h / fh)
        dw, dh = max(1, round(fw * scale)), max(1, round(fh * scale))
        x, y = offset + (w - dw) // 2, HEADER + (h - dh) // 2
        cv2.resize(frame, (dw, dh), dst=canvas[y:y+dh, x:x+dw])
        cv2.rectangle(canvas, (offset + 16, 14), (offset + 19, 29), color, -1)
        label(name, offset + 30, 28)
    minutes, seconds = divmod(round(index * 1000 / fps), 60000)
    label(f"Frame {index + 1:06d}    {minutes:02d}:{seconds // 1000:02d}.{seconds % 1000:03d}",
          canvas.shape[1] - 288, 28, MUTED, .53)
    y = HEADER + h + 27
    label("PAUSED" if paused else "PLAYING", 16, y, (88, 200, 255) if paused else ACCENT)
    label("A   Previous      D   Next      Space   " + ("Resume" if paused else "Pause") +
          "      Q / Esc   Exit", 164, y, MUTED, .54)
    return canvas


def _display(original, marked, index, fps, paused, deadline):
    """Return the requested index and pause state. Idle pauses do no inference."""
    while True:
        cv2.imshow(WINDOW, _comparison(original, marked, index, fps, paused))
        while True:
            delay = 50 if paused else max(1, round((deadline - perf_counter()) * 1000))
            key = cv2.waitKey(delay) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None, paused
            if key in (ord("a"), ord("A")):
                return max(0, index - 1), True
            if key in (ord("d"), ord("D")):
                return index + 1, True
            if key == 32:
                if paused:
                    return index + 1, False
                paused = True
                break
            if not paused and (key == 255 or perf_counter() >= deadline):
                return index + 1, False


@torch.inference_mode()
def run_video(source, weights=DEFAULT_WEIGHTS, device="cpu", conf=0.45, *, annotated=None,
              output=None, show=True, loop=True):
    """Play two files or run live inference. Save just the annotated stream once."""
    if not show and output is None:
        raise ValueError("choose a preview window or an output file")
    if annotated is not None and output is not None:
        raise ValueError("use --output with only the original input video")
    if not 0 <= conf <= 1:
        raise ValueError("confidence threshold must be in [0,1]")
    if show and sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("no display available, run with --output result.mp4 without --show")
    for path in (source, annotated):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(f"video not found: {path}")

    writer = None
    window = stopped = paused = False
    index = count = written = detections = detected_frames = 0
    passes = 1
    with FrameSource(source, annotated) as reader, ThreadPoolExecutor(max_workers=1) as pool:
        fps, (width, height) = reader.fps, reader.size
        if annotated is None:
            load_postprocessor()
            side, run, runtime = load_runtime(weights, device)
        else:
            side, runtime = None, {"backend": "prerecorded"}
        try:
            if output is not None:
                writer = _writer(Path(output), reader.size, fps)
            if show:
                _open_window(reader.size)
                window = True
            start = perf_counter()
            deadline = None
            item = _prepare(reader, index, side)
            while item is not None:
                original, marked, image, transform = item
                # Only this worker advances the capture while the current frame is in use.
                pending = pool.submit(_prepare, reader, index + 1, side)
                if marked is None:
                    marked = original.copy()
                    candidates = run(image[None].float() / 255)
                    rows = postprocess(candidates, transform, conf, frame=marked)
                    detections += len(rows)
                    detected_frames += int(len(rows) > 0)
                count += 1
                # Reviewing an earlier frame must never duplicate it in the saved file.
                if writer is not None and index == written:
                    writer.write(marked)
                    written += 1
                if show:
                    now = perf_counter()
                    deadline = now + 1 / fps if deadline is None else max(now, deadline + 1 / fps)
                while True:
                    target = index + 1
                    if show:
                        target, paused = _display(original, marked, index, fps, paused, deadline)
                        if paused or deadline is None or perf_counter() > deadline + 1 / fps:
                            deadline = None
                        if target is None:
                            stopped = True
                            break
                        if target == index:
                            continue
                    following = pending.result()
                    if target < index:
                        following = _prepare(reader, target, side)
                    if following is None:
                        if paused:
                            # D on the last frame holds it until the next command.
                            continue
                        if loop and writer is None:
                            target = 0
                            following = _prepare(reader, target, side)
                            if following is None:
                                raise OSError("cannot restart video")
                            passes += 1
                            deadline = None
                    index, item = target, following
                    break
                if stopped:
                    break
        finally:
            if writer is not None:
                writer.release()
            if window:
                cv2.destroyWindow(WINDOW)
    return {**runtime, "source": str(source), "weights": str(weights) if annotated is None else None,
            "annotated": str(annotated) if annotated else None, "passes_started": passes,
            "output": str(output) if output else None, "frames_written": written,
            "width": width, "height": height, "source_fps": fps, "frames": count, "skipped": 0,
            "frames_with_boards": detected_frames if annotated is None else None,
            "detections": detections if annotated is None else None,
            "stopped_by_user": stopped, "elapsed_s": round(perf_counter() - start, 3)}
