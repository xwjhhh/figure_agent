"""All fixed settings of the harness live here.

Everything in this file is part of the *fixed* harness: it is decided at design
time (or tuned once on the validation split) and never changes during training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Default fill / stroke per semantic role. Part of the fixed harness style.
ROLE_PALETTE: dict[str, tuple[str, str]] = {
    "input": ("#E3F0FB", "#4A90D9"),
    "data": ("#E3F0FB", "#4A90D9"),
    "output": ("#E8F5E9", "#43A047"),
    "model": ("#EDE7F6", "#7E57C2"),
    "ours": ("#FDE8D7", "#E07B39"),
    "baseline": ("#F5F5F5", "#9E9E9E"),
    "loss": ("#FBE3E3", "#D9534F"),
    "process": ("#F5F5F5", "#616161"),
    "annotation": ("#FFFFFF", "#9E9E9E"),
    "other": ("#F5F5F5", "#757575"),
}
CONTAINER_COLORS = ("#FAFAFA", "#BDBDBD")
EDGE_COLOR = "#424242"
TEXT_COLOR = "#212121"


@dataclass
class Config:
    # ---- canvas -------------------------------------------------------------
    canvas_w: int = 1600
    canvas_h: int = 800
    margin: float = 24.0

    # ---- fonts and text fitting (pinned fonts => deterministic measurement) --
    font_regular: str = str(FONT_DIR / "DejaVuSans.ttf")
    font_bold: str = str(FONT_DIR / "DejaVuSans-Bold.ttf")
    font_size: int = 16          # preferred label size for leaf elements
    title_font_size: int = 15    # container titles
    min_font_size: int = 10      # hard floor for readability
    shrink_floor: int = 12       # below this size, grow the box instead of shrinking text
    text_hpad: float = 10.0
    text_vpad: float = 6.0

    # ---- deterministic layout (L) and hygiene (H) ---------------------------
    gap: float = 28.0            # default sibling gap when it cannot be inferred
    pad: float = 16.0            # default container padding
    min_gap: float = 12.0        # minimum gap enforced when resolving overlaps
    snap_eps: float = 6.0        # centers closer than this are snapped together
    new_element_w: float = 150.0
    new_element_h: float = 56.0

    # ---- routing -------------------------------------------------------------
    edge_width: float = 1.8
    arrow_len: float = 9.0
    arrow_half_w: float = 4.5
    straight_min_overlap: float = 8.0

    # ---- rendering -------------------------------------------------------------
    png_scale: float = 1.0
    supersample: int = 2
    embed_font_in_svg: bool = False

    # ---- agents ------------------------------------------------------------
    planner_max_turns: int = 8
    editor_max_turns: int = 16
    edit_budget: int = 12            # max number of applied edits per figure
    max_edits_per_call: int = 6
    loop_token_budget: int = 600_000  # per agent loop (input + output)
    method_max_chars: int = 24_000
    repeat_warn: int = 3             # identical consecutive tool calls before a warning
    repeat_stop: int = 5             # ... before the loop is stopped

    # ---- pipeline ------------------------------------------------------------
    reuse_plan: bool = True          # replay from cached plan if present
    run_editor: bool = True

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
