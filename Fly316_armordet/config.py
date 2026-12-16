"""Defaults shared by Fly316_armordet training, evaluation and export."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT / "FLY316-dataset"
DEFAULT_WEIGHTS = PROJECT / "weights" / "Fly316_armordet_best.pt"
FORMAT = "Fly316_armordet"
# Checkpoints saved before the rename stored this name in their metadata.
LEGACY_FORMAT = "fly316-v2"
INPUT_SIDE = 640
CORNER_NAMES = ("LT", "LB", "RB", "RT")
COLORS = ("蓝", "红", "灰", "紫")
COLOR_NAMES = ("blue", "red", "gray", "purple")

# Extra crop height per end used by the whole-board reader.
PATTERN_MARGIN = 0.5
