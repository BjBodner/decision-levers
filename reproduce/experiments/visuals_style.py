"""Shared style and drawing helpers for the Phase-2 visuals (experiments/figures/visuals/).

Import from a figure script:
    from visuals_style import *      # (scripts live in experiments/, so the import is local)

Grammar (reports/visuals/visual_review_plan_v1.md §4):
  * one meaning per hue: information green, harm vermillion, no-effect grey, local combination purple,
    local classifier orange, bare model / Jev black, vendor = light grey band + dashed dark rule;
  * hues only on fills, strokes, chips, 15% tints and 3-px bars; all text in INK or MUTED;
  * confirmatory = filled / solid, exploratory = hollow / dashed;
  * sizes at final print size: titles 9 pt semibold, body 8, annotations 7.5, mono 7.5, floor 7.

Every plotted number comes from experiments/results/visuals_data_v2.csv via `v(key)`; `used` records the keys a
figure used so each script can write its own `<figure>_values.csv` trace.
"""
from __future__ import annotations

import csv
import itertools
import logging
import sys
from pathlib import Path

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUTDIR = ROOT / "experiments" / "figures" / "visuals"
OUTDIR.mkdir(parents=True, exist_ok=True)
DATA = RES / "visuals_data_v2.csv"

# ---------------------------------------------------------------- colour roles
GREEN = "#009E73"     # information added / the examples prompt
VERM = "#D55E00"      # wrong information / harm
GREY = "#7A7A7A"      # phrasing / no effect
PURPLE = "#CC79A7"    # local combination
ORANGE = "#E69F00"    # local classifier
BLACK = "#000000"     # bare model / Jev
INK = "#222222"
MUTED = "#666666"
RULE = "#BDBDBD"
VENDOR_BAND = "#EEEEEE"
VENDOR_RULE = "#444444"
LIGHT = "#D9D9D9"     # unchanged-right segment etc.
MID = "#9E9E9E"
WHITE = "#FFFFFF"
MINUS = "−"

# ---------------------------------------------------------------- type sizes (pt)
T_TITLE, T_BODY, T_NOTE, T_MONO, T_FLOOR = 9.0, 8.0, 7.5, 7.5, 7.0
FONT = "Segoe UI"
MONO = "Consolas"
SYMBOL = "Segoe UI Symbol"  # fallback for ✓ ✗ (missing from Segoe UI and Consolas)


def setup():
    plt.rcParams.update({
        "font.family": [FONT, SYMBOL], "font.size": T_BODY, "axes.titlesize": T_TITLE, "axes.labelsize": T_BODY,
        "xtick.labelsize": T_BODY, "ytick.labelsize": T_BODY, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
        "figure.dpi": 300,  # measure text at the export dpi: hinting at 100 dpi under-reports widths by up to ~8%
        "axes.spines.top": False, "axes.spines.right": False,
    })


setup()

# ---------------------------------------------------------------- data access
_DATA: dict[str, dict] = {}
used: dict[str, dict] = {}


def use_data(name: str):
    """Switch the data file (e.g. "visuals_data_v3.csv") before the first v() call."""
    global DATA
    DATA = RES / name
    _DATA.clear()
    used.clear()


def _load():
    if not _DATA:
        with open(DATA, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                _DATA[r["key"]] = r


def v(key: str) -> float:
    _load()
    r = _DATA[key]
    used[key] = r
    return float(r["value"])


def ci(key: str) -> tuple[float, float]:
    _load()
    r = _DATA[key]
    used[key] = r
    return float(r["ci_lo"]), float(r["ci_hi"])


def status(key: str) -> str:
    _load()
    return _DATA[key]["status"]


def paper_round(x: float, nd: int, mode: str = "frozen") -> float:
    """The paper's rounding rule (paper §2.5): values copied from the frozen tables keep the frozen code's printing,
    i.e. Python's round() (half-to-even on the full-precision value: 11.25 -> 11.2, 6.25 -> 6.2); every other value
    is rounded half away from zero (mode="away": -0.25 -> -0.3), which is what the text uses for derived numbers.
    The project has no check_numbers.py; the CSV keeps full precision so both rules reproduce."""
    if mode == "away":
        from decimal import ROUND_HALF_UP, Decimal
        q = Decimal(1).scaleb(-nd)
        return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    return round(x, nd)


def _fmt(x: float, nd: int, mode: str = "frozen") -> str:
    return f"{abs(paper_round(x, nd, mode)):.{nd}f}"


def sgn(x: float, nd: int = 1, mode: str = "frozen") -> str:
    """Signed number with a true minus sign."""
    s = _fmt(x, nd, mode)
    if float(s) == 0:
        return s
    return ("+" if x > 0 else MINUS) + s


def num(x: float, nd: int = 1, mode: str = "frozen") -> str:
    s = _fmt(x, nd, mode)
    return (MINUS + s) if x < 0 and float(s) != 0 else s


def trace_note(key: str, note: str):
    """Keep a used key in the trace with a note, e.g. "supports the wording; no number printed"."""
    _load()
    used[key] = dict(_DATA[key], note=note)


def write_trace(name: str):
    """Write every data row the figure used, with sources, to experiments/figures/visuals/<name>_values.csv."""
    out = OUTDIR / f"{name}_values.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "value", "ci_lo", "ci_hi", "unit", "status", "source_file",
                                          "source_locator", "formula", "note"])
        w.writeheader()
        for k, r in used.items():
            w.writerow({c: r.get(c, "") for c in w.fieldnames})
    return out


# ---------------------------------------------------------------- inch canvas for diagrams
def canvas(w_in: float, h_in: float):
    """A figure whose single axes spans it, in inch coordinates (0..w, 0..h)."""
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_in)
    ax.set_ylim(0, h_in)
    ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, ec=INK, fc=WHITE, lw=0.9, dashed=False, r=0.04, z=2, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw,
                       ls=(0, (3, 1.6)) if dashed else "-", zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def tint(color: str, a: float = 0.15) -> tuple:
    c = matplotlib.colors.to_rgb(color)
    return tuple(1 - a * (1 - ch) for ch in c)


def txt(ax, x, y, s, size=T_BODY, color=INK, ha="left", va="center", weight="normal", family=None, z=5, **kw):
    if size < T_FLOOR:
        raise ValueError(f"font {size} below the {T_FLOOR}-pt floor: {s!r}")
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight,
                   family=[family or FONT, SYMBOL], zorder=z, **kw)


def arrow(ax, x0, y0, x1, y1, color=INK, lw=0.9, dashed=False, z=3, head=6, style="-|>", shrink=0):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"{style},head_length={head * 0.08},head_width={head * 0.05}",
                        color=color, lw=lw, ls=(0, (3, 1.6)) if dashed else "-", zorder=z,
                        shrinkA=shrink, shrinkB=shrink, mutation_scale=10)
    ax.add_patch(a)
    return a


def line(ax, xs, ys, color=INK, lw=0.9, dashed=False, z=3):
    return ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3, 1.6)) if dashed else "-", zorder=z,
                   solid_capstyle="butt")[0]


def bar3(ax, x, y0, y1, color, dashed=False, z=4):
    """3-px vertical colour bar (status / category cue next to ink text)."""
    return ax.plot([x, x], [y0, y1], color=color, lw=2.2, ls=(0, (2, 1.2)) if dashed else "-",
                   solid_capstyle="butt", zorder=z)[0]


def cylinder(ax, x, y, w=0.26, h=0.2, ec=INK, fc=WHITE, lw=0.8, z=2):
    """Small database cylinder centred at (x, y)."""
    e = h * 0.28
    ax.add_patch(Rectangle((x - w / 2, y - h / 2 + e / 2), w, h - e, fc=fc, ec="none", zorder=z))
    ax.plot([x - w / 2, x - w / 2], [y - h / 2 + e / 2, y + h / 2 - e / 2], color=ec, lw=lw, zorder=z + 0.1)
    ax.plot([x + w / 2, x + w / 2], [y - h / 2 + e / 2, y + h / 2 - e / 2], color=ec, lw=lw, zorder=z + 0.1)
    ax.add_patch(Ellipse((x, y - h / 2 + e / 2), w, e, fc=fc, ec=ec, lw=lw, zorder=z + 0.05))
    ax.add_patch(Rectangle((x - w / 2 + lw / 200, y - h / 2 + e / 2), w - lw / 100, h / 2, fc=fc, ec="none", zorder=z + 0.06))
    ax.add_patch(Ellipse((x, y + h / 2 - e / 2), w, e, fc=fc, ec=ec, lw=lw, zorder=z + 0.2))


def diamond(ax, x, y, w, h, ec=ORANGE, fc=WHITE, lw=1.1, z=2):
    ax.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], closed=True, ec=ec, fc=fc,
                         lw=lw, zorder=z))


def ext(t):
    """Bounding box of a text artist in its axes' data units, measured with the figure's renderer (no full redraw)."""
    r = t.figure.canvas.get_renderer()
    return t.get_window_extent(renderer=r).transformed(t.axes.transData.inverted())


def chip(ax, x, y, s, ec=INK, fc=WHITE, size=T_NOTE, dashed=False, pad_x=0.05, h=0.15, z=6, ha="center",
         weight="normal"):
    """Rounded chip with ink text; width fitted to the text (needs a draw)."""
    t = txt(ax, x, y, s, size=size, ha=ha, z=z + 1, weight=weight)
    bb = ext(t)
    w = bb.width + 2 * pad_x
    x0 = bb.x0 - pad_x
    rbox(ax, x0, y - h / 2, w, h, ec=ec, fc=fc, lw=0.8, dashed=dashed, r=h / 2, z=z)
    return t, (x0, w)


# ---------------------------------------------------------------- QA: overlaps and bounds
def check_layout(fig, allow: set[tuple[str, str]] | None = None, pad_px: float = 0.5, strict=True):
    """Fail if any two visible text artists overlap, or if any text leaves the figure."""
    allow = allow or set()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = []
    for t in texts:
        bb = t.get_window_extent(renderer=r)
        boxes.append((t, bb))
    W, H = fig.bbox.width, fig.bbox.height
    problems = []
    for t, bb in boxes:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            problems.append(f"OUT OF FIGURE: {t.get_text()!r}")
        if t.get_fontsize() < T_FLOOR - 1e-6:
            problems.append(f"BELOW FLOOR ({t.get_fontsize()} pt): {t.get_text()!r}")
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if (t1.get_text(), t2.get_text()) in allow or (t2.get_text(), t1.get_text()) in allow:
            continue
        ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ix > pad_px and iy > pad_px:
            problems.append(f"OVERLAP: {t1.get_text()!r} x {t2.get_text()!r}")
    for p in problems:
        print("  layout:", p)
    if problems and strict:
        raise SystemExit(f"{len(problems)} layout problem(s); not saved")
    return problems


def save(fig, name: str, allow=None, strict=True):
    check_layout(fig, allow=allow, strict=strict)
    png = OUTDIR / f"{name}.png"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(OUTDIR / f"{name}.pdf", facecolor="white")
    trace = write_trace(name)
    print(f"wrote {png.relative_to(ROOT)} (+ .pdf, {trace.name}); size {fig.get_size_inches()} in")
    return png
