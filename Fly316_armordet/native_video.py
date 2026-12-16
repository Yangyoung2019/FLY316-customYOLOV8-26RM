"""Build and call the local C++ video decoder, NMS and overlay renderer."""
import ctypes as ct
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import tempfile

import numpy as np
import torch


def _build(source, output):
    try:
        flags = subprocess.check_output(
            ["pkg-config", "--cflags", "--libs-only-L", "opencv4"], text=True, stderr=subprocess.STDOUT)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            binary = Path(tmp) / "boards.so"
            cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off",
                   "-fPIC", "-shared", *shlex.split(flags), str(source), "-o", str(binary),
                   "-lopencv_imgproc", "-lopencv_core"]
            subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
            binary.replace(output)
    except (OSError, subprocess.CalledProcessError) as exc:
        reason = getattr(exc, "output", None) or str(exc)
        raise RuntimeError("C++ 后处理编译失败。Ubuntu 请安装 g++ pkg-config libopencv-dev。\n"
                           + reason) from exc


@lru_cache(maxsize=1)
def load_postprocessor():
    source = Path(__file__).resolve().with_name("postprocess.cpp")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = source.parent / "__pycache__"
    cache.mkdir(exist_ok=True)
    binary = cache / f"postprocess-{platform.machine()}-{digest}.so"
    try:
        library = ct.CDLL(str(binary))
    except OSError:
        # Also rebuild if an OpenCV upgrade invalidated the cached shared library.
        _build(source, binary)
        library = ct.CDLL(str(binary))
    function = library.board_postprocess
    function.restype = ct.c_int
    function.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int,
                         ct.c_float, ct.c_float, ct.c_float, ct.c_float, ct.c_float,
                         ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t]
    return function


def postprocess(candidates, transform, conf=0.45, *, frame=None):
    """Return decoded CPU rows and optionally draw on a writable BGR buffer."""
    if candidates.ndim != 2 or candidates.shape[1] != 21:
        raise ValueError("expected [N,21] candidates")
    if not 0 <= conf <= 1 or not all(math.isfinite(s) and s > 0 for s in transform.scale):
        raise ValueError("invalid confidence or letterbox scale")
    width, height = transform.size
    if width < 1 or height < 1:
        raise ValueError("invalid video size")
    pixels, step = None, 0
    if frame is not None:
        if (frame.dtype != np.uint8 or frame.shape != (height, width, 3)
                or not frame.flags.writeable or frame.strides[1:] != (3, 1)
                or frame.strides[0] < width * 3):
            raise ValueError("expected writable uint8 BGR frame matching the original video size")
        pixels, step = frame.ctypes.data, frame.strides[0]
    raw = candidates.detach().to(device="cpu", dtype=torch.float32).contiguous()
    result = torch.empty_like(raw)
    error = ct.create_string_buffer(1024)
    n = load_postprocessor()(raw.data_ptr(), len(raw), width, height, *transform.scale,
                             *transform.pad, conf, result.data_ptr(), pixels, step, error, len(error))
    if n < 0:
        raise RuntimeError(error.value.decode(errors="replace"))
    return result[:n]
