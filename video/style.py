"""Shared look and helpers for the agent-rag-evals-playground overview video.

One colour = one meaning, reused in every chapter, so the viewer learns the vocabulary:

    BLUE    LLM / agent            ORANGE  documents, retrieval, tools
    PURPLE  LangGraph / state      TEAL    memory / storage
    GREEN   grounded, pass         RED     hallucination, fail
    YELLOW  questions, highlight
"""
# Manim's API is used through `from manim import *`, its standard idiom.
# ruff: noqa: F403, F405

import datetime

import manimpango
from manim import *


def _pick_font(preferred, fallback):
    """First installed font from `preferred`, so the project also renders on Linux and macOS."""
    available = set(manimpango.list_fonts())
    return next((name for name in preferred if name in available), fallback)


FONT = _pick_font(["Segoe UI", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"], "Sans")
MONO = _pick_font(["Consolas", "Cascadia Mono", "Menlo", "DejaVu Sans Mono", "Courier New"], "Monospace")

BG = "#0d1117"
FG = "#e6edf3"
MUTED = "#9da7b3"
PANEL = "#161b22"
BORDER = "#30363d"
BLUE = "#58a6ff"
ORANGE = "#f0883e"
PURPLE = "#bc8cff"
GREEN = "#3fb950"
RED = "#f85149"
YELLOW = "#e3b341"
TEAL = "#39c5cf"

config.background_color = BG

CAPTION_SIZE = 26
TOTAL_CHAPTERS = 8


# --------------------------------------------------------------------------- text
def T(text, size=24, color=FG, mono=False, bold=False):
    """Text in the project font. Never go below size 20: smaller text is unreadable on mobile."""
    return Text(
        text,
        font=MONO if mono else FONT,
        font_size=size,
        color=color,
        weight=BOLD if bold else NORMAL,
    )


def stack(*rows, gap=0.12, align=LEFT):
    """Rows of text, one Text per row (Text with \\n left-aligns oddly)."""
    return VGroup(*rows).arrange(DOWN, buff=gap, aligned_edge=align)


def fit(mob, max_width):
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob


# --------------------------------------------------------------------------- shapes
def card(label, w=2.4, h=0.9, color=BLUE, size=22, sub=None, fill=PANEL, label_color=FG):
    """Rounded box with a label (and an optional muted second line)."""
    rect = RoundedRectangle(
        width=w, height=h, corner_radius=0.14,
        stroke_color=color, stroke_width=3, fill_color=fill, fill_opacity=1,
    )
    title = T(label, size, label_color, bold=bool(sub))
    if sub:
        body = VGroup(title, T(sub, max(size - 3, 20), MUTED)).arrange(DOWN, buff=0.07)
    else:
        body = title
    fit(body, w - 0.3).move_to(rect)
    return VGroup(rect, body)


def chip(text, color=BLUE, size=20, fill_opacity=0.16):
    """Small pill label."""
    label = T(text, size, color)
    pill = RoundedRectangle(
        width=label.width + 0.4, height=label.height + 0.26, corner_radius=0.2,
        stroke_color=color, stroke_width=2, fill_color=color, fill_opacity=fill_opacity,
    )
    label.move_to(pill)
    return VGroup(pill, label)


def bubble(text_rows, color=BLUE, w=5.4, size=24, fill=PANEL):
    """Chat bubble holding one or more rows of text."""
    rows = stack(*[T(r, size, FG) for r in text_rows], gap=0.08)
    rect = RoundedRectangle(
        width=w, height=rows.height + 0.5, corner_radius=0.22,
        stroke_color=color, stroke_width=3, fill_color=fill, fill_opacity=1,
    )
    rows.move_to(rect)
    return VGroup(rect, rows)


def arr(a, b, color=MUTED, width=3, buff=0.1, dashed=False):
    """Straight arrow between two points (or mobjects' edge points)."""
    if dashed:
        line = DashedLine(a, b, dash_length=0.12, color=color, stroke_width=width)
        direction = normalize(np.array(b) - np.array(a))
        tip = Arrow(
            np.array(b) - direction * 0.28, b, buff=0, color=color, stroke_width=width,
            tip_length=0.22, max_tip_length_to_length_ratio=1.0,
        )
        return VGroup(line, tip)
    return Arrow(
        a, b, buff=buff, color=color, stroke_width=width,
        tip_length=0.2, max_tip_length_to_length_ratio=0.45,
    )


def check_icon(color=GREEN, size=0.34):
    mark = VMobject(color=color).set_points_as_corners(
        [LEFT * 0.5 + UP * 0.0, LEFT * 0.15 + DOWN * 0.38, RIGHT * 0.55 + UP * 0.5]
    )
    mark.set_stroke(color=color, width=7).scale(size / 0.55)
    return mark


def cross_icon(color=RED, size=0.34):
    a = Line(UL, DR, color=color, stroke_width=7)
    b = Line(UR, DL, color=color, stroke_width=7)
    return VGroup(a, b).scale(size / 1.4)


def pause_icon(color=YELLOW, size=0.3):
    bars = VGroup(*[Rectangle(width=0.14, height=0.42, fill_color=color, fill_opacity=1, stroke_width=0)
                    for _ in range(2)]).arrange(RIGHT, buff=0.12)
    return bars.scale(size / 0.42)


def db_icon(color=TEAL, w=0.9, h=1.0):
    """Database cylinder."""
    rx, ry = w / 2, h * 0.14
    body_h = h - 2 * ry
    bottom = Ellipse(width=w, height=2 * ry, stroke_color=color, stroke_width=3, fill_color=PANEL, fill_opacity=1)
    bottom.shift(DOWN * body_h / 2)
    body = Rectangle(width=w, height=body_h, stroke_width=0, fill_color=PANEL, fill_opacity=1)
    left = Line(LEFT * rx + UP * body_h / 2, LEFT * rx + DOWN * body_h / 2, color=color, stroke_width=3)
    right = Line(RIGHT * rx + UP * body_h / 2, RIGHT * rx + DOWN * body_h / 2, color=color, stroke_width=3)
    top = Ellipse(width=w, height=2 * ry, stroke_color=color, stroke_width=3, fill_color=PANEL, fill_opacity=1)
    top.shift(UP * body_h / 2)
    return VGroup(bottom, body, left, right, top)


def ram_icon(color=ORANGE, w=1.1, h=0.55):
    """A RAM stick: a board with chips and pins."""
    board = Rectangle(width=w, height=h, stroke_color=color, stroke_width=3, fill_color=PANEL, fill_opacity=1)
    chips = VGroup(*[Rectangle(width=0.18, height=0.2, stroke_width=0, fill_color=color, fill_opacity=0.9)
                     for _ in range(4)]).arrange(RIGHT, buff=0.1).move_to(board).shift(UP * 0.06)
    pins = VGroup(*[Rectangle(width=0.05, height=0.1, stroke_width=0, fill_color=color, fill_opacity=0.9)
                    for _ in range(9)]).arrange(RIGHT, buff=0.06).next_to(board, DOWN, buff=0.03)
    return VGroup(board, chips, pins)


def doc_icon(color=ORANGE, w=0.7, h=0.9):
    page = RoundedRectangle(width=w, height=h, corner_radius=0.08, stroke_color=color, stroke_width=3,
                            fill_color=PANEL, fill_opacity=1)
    rows = VGroup(*[Line(LEFT * (w * 0.32), RIGHT * (w * 0.32 - k * 0.07), color=color, stroke_width=3)
                    for k in range(4)]).arrange(DOWN, buff=0.13).move_to(page)
    return VGroup(page, rows)


def progress_dots(current, total=TOTAL_CHAPTERS):
    dots = VGroup()
    for i in range(1, total + 1):
        if i == current:
            dot = Dot(radius=0.1, color=YELLOW)
        elif i < current:
            dot = Dot(radius=0.07, color=MUTED)
        else:
            dot = Circle(radius=0.07, stroke_color=MUTED, stroke_width=2)
        dots.add(dot)
    return dots.arrange(RIGHT, buff=0.2)


def chapter_header(index, title):
    badge = Circle(radius=0.27, fill_color=YELLOW, fill_opacity=1, stroke_width=0)
    number = T(str(index), 26, BG, bold=True).move_to(badge)
    label = T(title, 32, FG, bold=True)
    left = VGroup(VGroup(badge, number), label).arrange(RIGHT, buff=0.25).to_corner(UL, buff=0.45)
    right = progress_dots(index).to_corner(UR, buff=0.55)
    return VGroup(left, right)


# --------------------------------------------------------------------------- captions
def _caption_mob(text):
    rows = VGroup(*[T(line, CAPTION_SIZE, FG) for line in text.split("|")]).arrange(DOWN, buff=0.1)
    fit(rows, 12.4)
    back = RoundedRectangle(
        width=rows.width + 0.6, height=rows.height + 0.3, corner_radius=0.16,
        stroke_width=0, fill_color=BG, fill_opacity=0.9,
    )
    rows.move_to(back)
    group = VGroup(back, rows)
    return group.to_edge(DOWN, buff=0.3)


def _window(start, end):
    """Rate function: stays at 0 until `start`, eases to 1 at `end` (both are fractions of the play)."""
    return lambda t: smooth(float(np.clip((t - start) / (end - start), 0.0, 1.0)))


def glow(mob, color=YELLOW, run_time=0.8, buff=0.1):
    """Highlight a card or bubble with an outline that draws, then fades.

    Indicate() recolours the whole shape, so on a filled card it paints over the label.
    """
    frame = SurroundingRectangle(mob, color=color, buff=buff, corner_radius=0.2, stroke_width=4)
    return Succession(Create(frame, run_time=run_time / 2), FadeOut(frame, run_time=run_time / 2))


READ_BASE, READ_CPS = 0.7, 16.0  # a caption stays up at least READ_BASE + characters / READ_CPS seconds


def _finish_reading(scene):
    """Hold the picture until the current caption has been on screen long enough to read."""
    start = getattr(scene, "_caption_start", None)
    if start is not None:
        missing = scene._caption_needed - (scene.manager.time - start)
        if missing > 0.05:
            scene.wait(missing)


def _end_subtitle(scene, offset=0.0):
    """Close the subtitle of the caption that is leaving the screen, so the .srt matches the video."""
    sub = getattr(scene, "_caption_sub", None)
    if sub is not None:
        sub.end = datetime.timedelta(seconds=float(scene.manager.time + offset))
        scene._caption_sub = None


def say(scene, text, *anims, hold=2.0, run_time=0.7):
    """Swap the on-screen caption (use | for a line break), play `anims` with it, then hold.

    The old caption fades out before the new one fades in, so the two never overlap, and it is
    never swapped before the viewer has had time to read it. The same text is registered as a
    subtitle that lasts as long as the caption stays on screen, so rendering also writes a
    matching .srt file.
    """
    _finish_reading(scene)
    plain = text.replace("|", " ")
    new = _caption_mob(text)
    old = getattr(scene, "_caption", None)
    cut = min(0.45, 0.3 / run_time)
    shown_at = cut * run_time if old else 0.0
    _end_subtitle(scene, shown_at)
    scene.add_subcaption(plain, duration=run_time + hold, offset=shown_at)
    scene._caption_sub = scene.manager.file_writer.subcaptions[-1]
    scene._caption_start = scene.manager.time + shown_at
    scene._caption_needed = READ_BASE + len(plain) / READ_CPS
    if old:
        swap = [FadeOut(old, shift=DOWN * 0.15, rate_func=_window(0.0, cut)),
                FadeIn(new, shift=UP * 0.15, rate_func=_window(cut, 1.0))]
    else:
        swap = [FadeIn(new, shift=UP * 0.15)]
    scene.play(*swap, *anims, run_time=run_time)
    scene._caption = new
    if hold:
        scene.wait(hold)


def clear_caption(scene, run_time=0.4):
    old = getattr(scene, "_caption", None)
    if old:
        _finish_reading(scene)
        _end_subtitle(scene)
        scene.play(FadeOut(old), run_time=run_time)
        scene._caption = None
        scene._caption_start = None


def fade_all(scene, run_time=0.7):
    """End-of-chapter cleanup. The caption is among scene.mobjects, so reset its handle too."""
    if scene.mobjects:
        _finish_reading(scene)
        _end_subtitle(scene)
        scene.play(*[FadeOut(m) for m in scene.mobjects], run_time=run_time)
    scene._caption = None
    scene._caption_start = None
