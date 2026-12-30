"""Composite the 2x Cheetah overlay on RGB frames from render_cheetah_blender."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

from render_cheetah_blender import (
    BG, BOLD, FONT_DIR, HEIGHT, WIDTH, frame_list, get_hud_state, top_anchor, zone_centers,
)

S = 2
SIZE = WIDTH, HEIGHT
REGULAR = str(Path(FONT_DIR) / "DejaVuSans.ttf")
MONO = str(Path(FONT_DIR) / "DejaVuSansMono-Bold.ttf")
SUBTITLE = "Erasure recovery + silent bit-rot self-healing (2e + s ≤ R)"
LEGEND = (("Data", "#0ea5e9"), ("Parity", "#f59e0b"), ("Erased", "#f43f5e"),
          ("Corrupt", "#ec4899"), ("Healed", "#10b981"))
CALLOUTS = {
    "erased": ("✕ ERASED", "#1f1120", "#f43f5e", "#fda4af"),
    "corrupt": ("! SILENT BIT-ROT", "#231024", "#ec4899", "#f9a8d4"),
    "located": ("! CORRUPTION LOCATED", "#241c0d", "#fbbf24", "#fde68a"),
    "rebuilt": ("✓ REBUILT", "#0b241d", "#10b981", "#6ee7b7"),
    "healed": ("✓ HEALED", "#0b241d", "#10b981", "#6ee7b7"),
}
# Narrative, narrative ink, badge, badge ink, muted bezel stroke.
STATES = (
    ("Protected 5 + 3 Reed-Solomon stripe — 5 data + 3 parity shards",
     "#38bdf8", "5 + 3 PROTECTED", "#38bdf8", "#235075"),
    ("Fault 1: Shard D2 erased (s = 1) — bay offline",
     "#fb7185", "2 FAULTS (2e+s = 3)", "#fb7185", "#753449"),
    ("Dual fault: D2 erased (s = 1) + silent bit-rot on D5 (e = 1)",
     "#f472b6", "2 FAULTS (2e+s = 3)", "#fb7185", "#773656"),
    ("Single-pass verify locates hidden bit-rot on D5 (2e + s = 3 ≤ R)",
     "#fbbf24", "LOCATED: D2, D5", "#fbbf24", "#755126"),
    ("Parity P1–P3 rebuilding erased D2 & healing D5 in-place...",
     "#34d399", "HEALING (2 / 2)", "#34d399", "#176458"),
    ("✓ Erased D2 rebuilt & silent bit-rot on D5 healed — 0 extra parity",
     "#34d399", "8 / 8 VERIFIED", "#34d399", "#176458"),
)


@lru_cache(None)
def font(path, size):
    return ImageFont.truetype(path, round(size*S))


def measure(text, face):
    x0, _, x1, _ = face.getbbox(text)
    return (x1-x0)/S


def label(draw, x, y, text, face, color, *, center=False, top=False):
    """Place actual ink bounds in logical pixels, independent of font ascent."""
    l, t, r, b = face.getbbox(text)
    px = x*S - ((r+l)/2 if center else l)
    py = y*S - (t if top else (t+b)/2)
    draw.text((round(px), round(py)), text, font=face, fill=color)


def rect(draw, xy, radius, fill, outline=None):
    x, y, right, bottom = (round(n*S) for n in xy)
    draw.rounded_rectangle((x, y, right-1, bottom-1), radius=round(radius*S),
                           fill=fill, outline=outline, width=S)


def tracked(draw, x, y, text):
    face = font(BOLD, 9.5)
    spacing = 1.6  # supersampled pixels
    advances = [face.getlength(c)+spacing for c in text]
    pen = x*S - (sum(advances)-spacing)/2
    _, t, _, b = face.getbbox(text)
    baseline = round(y*S-(t+b)/2)
    for ch, step in zip(text, advances):
        draw.text((round(pen), baseline), ch, font=face, fill="#94a3b8")
        pen += step


def legend_left():
    return 824 - sum(13 + measure(text, font(REGULAR, 10)) for text, _ in LEGEND) - 16*(len(LEGEND)-1)


def header_clearance():
    return legend_left() - (16 + measure(SUBTITLE, font(REGULAR, 10)))


@lru_cache(maxsize=1)
def static_layer():
    canvas = Image.new("RGBA", (WIDTH*S, HEIGHT*S))
    draw = ImageDraw.Draw(canvas)
    rect(draw, (1, 1, WIDTH-1, HEIGHT-1), 10, None, "#243452")
    label(draw, 16, 8, "Cheetah Reed-Solomon", font(BOLD, 15), "#f8fafc", top=True)
    regular = font(REGULAR, 10)
    label(draw, 16, 26, SUBTITLE, regular, "#94a3b8", top=True)
    assert header_clearance() >= 24, "Legend collides with the subtitle"
    x = legend_left()
    for i, (text, color) in enumerate(LEGEND):
        if i:
            rect(draw, (x-9, 17, x-7, 19), 1, "#94a3b8")
        rect(draw, (x, 14, x+8, 22), 2, color)
        label(draw, x+13, 14, text, regular, "#cbd5e1", top=True)
        x += 13 + measure(text, regular) + 16
    for center, text in zip(zone_centers(), ("DATA SHARDS (K = 5)", "PARITY (R = 3)")):
        tracked(draw, center, 54, text)
    return canvas


@dataclass(frozen=True)
class Layout:
    act: int
    pills: tuple
    left_text_right_edge: float
    right_pill_left_edge: float
    reset: float


@lru_cache(None)
def layout(f):
    state = get_hud_state(f)
    # Change copy at the dimmest point, so two lines never ghost together.
    reset = state["reset"]
    act = 0 if reset >= .5 else state["act"]
    narrative, _, badge, _, _ = STATES[act]
    left = 24 + measure(narrative, font(BOLD, 10.5))
    right = 818 - 16 - measure(badge, font(MONO, 10))
    assert left + 14 < right, f"Status collision at frame {f}"
    pills = []
    for i, key in state["pills"].items():
        x = top_anchor(i)[0]
        half = measure(CALLOUTS[key][0], font(BOLD, 9.5))/2 + 9
        pills.append((key, x, (x-half, 66, x+half, 84)))
    return Layout(act, tuple(pills), left, right, reset)


@lru_cache(maxsize=32)
def overlay(boxes):
    """Only a handful of distinct HUDs occur. Reuse their exact AA edges."""
    canvas = static_layer().copy()
    draw = ImageDraw.Draw(canvas)
    for key, x, xy in boxes.pills:
        text, fill, stroke, ink = CALLOUTS[key]
        rect(draw, xy, 9, fill, stroke)
        label(draw, x, 75, text, font(BOLD, 9.5), ink, center=True)

    narrative, ink, badge, accent, stroke = STATES[boxes.act]
    fading = 0 < boxes.reset < 1
    if fading:
        old, new = (ImageColor.getrgb(STATES[i][-1]) for i in (-1, 0))
        stroke = tuple(round(a+(b-a)*boxes.reset) for a, b in zip(old, new))
    rect(draw, (14, 242, 826, 268), 6, "#162033", stroke)
    if fading:
        empty_footer = canvas.crop((14*S, 242*S, 826*S, 268*S))
    label(draw, 24, 255, narrative, font(BOLD, 10.5), ink)
    left = boxes.right_pill_left_edge
    rect(draw, (left, 246, 818, 264), 9, BG, accent)
    label(draw, left+8, 255, badge, font(MONO, 10), accent)
    if fading:
        footer = canvas.crop((14*S, 242*S, 826*S, 268*S))
        canvas.paste(Image.blend(empty_footer, footer, abs(1-2*boxes.reset)), (14*S, 242*S))
    return canvas.resize(SIZE, Image.Resampling.LANCZOS)


def composite_frame(src, dst, f):
    hud = overlay(layout(f))
    with Image.open(src) as frame:
        if frame.size != SIZE:
            raise ValueError(f"{src} is {frame.size}, expected {SIZE}")
        result = Image.alpha_composite(frame.convert("RGBA"), hud)
    result.convert("RGB").save(dst, format="PNG")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=frame_list)
    args = parser.parse_args(argv)
    frames = args.frames
    if frames is None:
        sources = sorted(args.input_dir.glob("frame_[0-9][0-9][0-9][0-9].png"))
        frames = [int(path.stem[-4:]) for path in sources]
        if not frames:
            parser.error(f"No frame_NNNN.png files in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        name = f"frame_{f:04d}.png"
        composite_frame(args.input_dir / name, args.output_dir / name, f)


if __name__ == "__main__":
    main()
