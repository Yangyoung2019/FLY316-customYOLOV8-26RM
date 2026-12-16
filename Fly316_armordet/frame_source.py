"""Frame-accurate playback of one video or an aligned raw/annotated pair."""

from collections import OrderedDict
from math import isclose, isfinite
from pathlib import Path

import cv2


_CACHE_BYTES = 64 * 1024 * 1024


def _capture(path):
    # Limit frame queues when two HD decoders share a many-core machine.
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(str(path))


class FrameSource:
    """Use as a context manager. Returned BGR frames are shared with the cache."""

    def __init__(self, source, annotated=None):
        self._paths = [Path(source)]
        if annotated is not None:
            self._paths.append(Path(annotated))
        self._captures = []
        self._cache = OrderedDict()

    def __enter__(self):
        self._end = None
        self._capacity = 1
        self._shapes = None
        try:
            self._open()
            rates = [cap.get(cv2.CAP_PROP_FPS) for cap in self._captures]
            if any(not isfinite(rate) or rate <= 0 for rate in rates):
                raise ValueError(f"invalid video FPS: {rates}")
            if not isclose(rates[0], rates[-1], rel_tol=0.001):
                raise ValueError(f"source and annotated FPS differ: {rates[0]} vs {rates[1]}")
            self.fps = rates[0]
            first = self.read(0)
            if first is None:
                raise OSError(f"no decodable frames in {self._paths}")
            self.size = first[0].shape[1::-1]
            self._shapes = [frame.shape for frame in first if frame is not None]
            frame_bytes = sum(frame.nbytes for frame in first if frame is not None)
            self._capacity = max(1, min(120, _CACHE_BYTES // frame_bytes))
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for cap in self._captures:
            cap.release()
        self._captures.clear()
        self._cache.clear()

    def _open(self):
        self.close()
        for path in self._paths:
            cap = _capture(path)
            self._captures.append(cap)
            if not cap.isOpened():
                raise OSError(f"cannot open video: {path}")
        self._next = 0

    def read(self, index: int):
        """Return (raw, annotated or None), or None outside the common frame range."""
        if not self._captures:
            raise RuntimeError("FrameSource is closed")
        if index < 0 or (self._end is not None and index >= self._end):
            return None
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]

        # Some AVIs have no index and silently seek to a different frame.
        # Refill a block on rewind so consecutive backward steps stay cheap.
        if index < self._next:
            self._open()
            start = max(0, index - self._capacity + 1)
        else:
            start = max(self._next, index - 1)

        while self._next < start:
            if not all(cap.grab() for cap in self._captures):
                self._end = self._next
                return None
            self._next += 1
        while self._next <= index:
            frames = []
            for i, cap in enumerate(self._captures):
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._end = self._next
                    return None
                if self._shapes and frame.shape != self._shapes[i]:
                    raise ValueError(f"frame dimensions changed during playback: {self._paths[i]}")
                frames.append(frame)
            self._cache[self._next] = (frames[0], frames[1] if len(frames) == 2 else None)
            if len(self._cache) > self._capacity:
                self._cache.popitem(last=False)
            self._next += 1
        return self._cache[index]
