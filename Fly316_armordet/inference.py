"""PyTorch and ONNX inference, single-image overlays and ONNX export."""
import io
from pathlib import Path

import torch
from PIL import ImageDraw

from .config import COLOR_NAMES, CORNER_NAMES, INPUT_SIDE
from .data import letterbox
from .metrics import as_dict, decode
from .model import CANDIDATES, load_model


def load_runtime(weights, device):
    """Return input side, single-image forward callable and backend details.

    The callable takes a normalized float32 CPU batch of one and returns [N,21]
    raw candidates on CPU, including the original board logit.
    """
    if Path(weights).suffix.lower() == ".onnx":
        import onnxruntime as ort

        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        session = ort.InferenceSession(str(weights), options, providers=[provider])
        if session.get_providers()[0] != provider:
            raise RuntimeError(f"{provider} unavailable, refusing to fall back to CPU")
        session.disable_fallback()

        def run(x):
            result, = session.run(None, {"images": x.numpy()})
            return torch.from_numpy(result[0])

        return INPUT_SIDE, run, {"backend": "onnxruntime", "version": ort.__version__, "provider": provider}

    model = load_model(weights, device)

    def run(x):
        # Returning CPU rows also synchronizes a CUDA forward pass.
        return model(x.to(device))[0].cpu()

    return model.side, run, {"backend": "torch", "version": torch.__version__}


@torch.inference_mode()
def predict(model, photo, conf=0.45, *, raw=False):
    """Raw candidates use model pixels. Filtered candidates use original pixels."""
    image, transform = letterbox(photo, model.side)
    device = next(model.parameters()).device
    candidates = model(image[None].to(device, dtype=torch.float32) / 255)[0].cpu()
    return candidates if raw else decode(candidates, transform, conf)


def draw_boards(photo, rows):
    """Outline each detection and show its colour ID, digit and objectness."""
    preview = photo.convert("RGB")
    draw = ImageDraw.Draw(preview)
    for board in as_dict(rows)["pages"]:
        xy = [tuple(point) for point in board["corners"]]
        draw.line(xy + xy[:1], fill="#00f3bd", width=2)
        for name, (x, y) in zip(CORNER_NAMES, xy):
            draw.ellipse((x-3, y-3, x+3, y+3), fill="#ff6b30")
            draw.text((x+5, y), name, fill="white", stroke_width=2, stroke_fill="#183238")
        color = board["color"]
        label = f"{board['digit']}  /  {COLOR_NAMES[color]} ({color})  /  {board['page_confidence']:.2f}"
        x = max(2, min(min(p[0] for p in xy), preview.width - draw.textlength(label) - 4))
        y = max(2, min(p[1] for p in xy) - 17)
        draw.text((x, y), label, fill="white", stroke_width=2, stroke_fill="#183238")
    return preview


def export_onnx(model, output):
    """Export a single fixed-size RGB input and one unfiltered candidate tensor."""
    import onnx

    if model.side != INPUT_SIDE:
        raise ValueError(f"export requires {INPUT_SIDE} x {INPUT_SIDE} inputs")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output}: choose a new ONNX file")
    output.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros((1, 3, model.side, model.side), device=next(model.parameters()).device)
    buffer = io.BytesIO()
    torch.onnx.export(model.eval(), (sample,), buffer, opset_version=17, dynamo=False,
                      input_names=["images"], output_names=["candidates"])
    exported = onnx.load_model_from_string(buffer.getvalue())
    onnx.checker.check_model(exported)
    input_tensor, = exported.graph.input
    input_shape = [d.dim_value for d in input_tensor.type.tensor_type.shape.dim]
    if input_shape != [1, 3, INPUT_SIDE, INPUT_SIDE]:
        raise ValueError(f"unexpected ONNX input shape {input_shape}")
    result, = exported.graph.output
    shape = [d.dim_value for d in result.type.tensor_type.shape.dim]
    if shape != [1, CANDIDATES, 21]:
        raise ValueError(f"unexpected ONNX candidate shape {shape}")
    onnx.helper.set_model_props(exported, {
        "preprocess": "RGB float32 0..1, letterbox with 114/255",
        "corners": "LT LB RB RT (input pixels)",
        "objectness": "8: logit",
        "colors": "9..12: sigmoid, blue red gray/white purple",
        "patterns": "13..20: sigmoid, 0..7",
        "pattern_margin": str(model.pattern_margin),
        "reader": "axis-aligned RGB 40x48; whole-board validity",
        "symbol_contrast": "center-normalized gray + RGB" if model.reader.contrast else "RGB only",
        "color_samples": "2 lamps x 16 rows x 11 normal offsets including both halos, chroma-weighted",
    })
    with output.open("xb") as stream:
        stream.write(exported.SerializeToString())
    return {"file": str(output), "input": input_shape, "output": shape}
