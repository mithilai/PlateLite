# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Synthetic Indian licence-plate crops.

Pipeline: random registration text -> flat plate artwork -> damage/lighting ->
3D camera pose -> loose crop -> camera degradation -> IMG_H x IMG_W grayscale.
"""

from __future__ import annotations

import functools
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .charset import IMG_H, IMG_W, MAX_LEN, STATES
from .painted import UNIT, PaintedStyle

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
LEGEND_FONT = str(FONT_DIR / "barlow" / "Barlow-SemiBold.ttf")  # IND text, slogans, badges
# Never used for training: synthetic test scores are on unseen typefaces.
HELDOUT_FONTS = {"overpass", "chakrapetch", "archivonarrow", "staatliches", "domine", "robotoslab"}
HANDWRITTEN = {"kalam", "patrickhand", "permanentmarker"}
SERIF = {"librebaskerville", "librebodoni", "abrilfatface", "rozhaone", "arvo", "oldstandardtt",
         "notoserif", "domine", "bevan", "robotoslab", "ultra"}

LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # I and O are not issued in series
ALL_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"

# (background, ink, weight)
YELLOW, RED = (245, 196, 20), (190, 25, 30)
COLOURS = [
    ((238, 238, 235), (18, 18, 20), 58),  # private
    (YELLOW, (18, 18, 20), 28),  # commercial
    ((20, 120, 60), (240, 240, 240), 6),  # private EV
    ((20, 120, 60), (245, 205, 30), 4),  # commercial EV
    ((22, 22, 24), (245, 200, 30), 5),  # rental
    ((25, 25, 28), (235, 235, 235), 3),  # old style
    ((70, 150, 210), (245, 245, 245), 2),  # diplomatic
    (RED, (240, 240, 240), 4),  # trade / temporary
]


# --------------------------------------------------------------------- text


def _pick(rng, alphabet, n):
    return "".join(rng.choice(alphabet) for _ in range(n))


def random_plate(rng: random.Random) -> list[str]:
    """Return the registration as groups, e.g. ['MH', '12', 'AB', '1234']."""
    r = rng.random()
    if r < 0.05:  # temporary registration: T 1026 MH 1234 A (month, year, state, number)
        tail = rng.choice(["", *LETTERS[:12]])
        return [f"T{rng.randint(1, 12):02d}{rng.randint(19, 32)}", rng.choice(STATES), f"{rng.randint(1, 9999):04d}{tail}"]
    if r < 0.82:
        state = rng.choice(STATES)
        rto = f"{rng.randint(1, 99):02d}"
        if state == "DL" and rng.random() < 0.7:
            rto = str(rng.randint(1, 13))
            series = rng.choice("CSPRTE") + _pick(rng, LETTERS, rng.choice([1, 2, 2]))
        else:
            alphabet = LETTERS if rng.random() < 0.95 else ALL_LETTERS
            series = _pick(rng, alphabet, rng.choices([0, 1, 2, 3], [2, 20, 70, 8])[0])
        number = f"{rng.randint(1, 9999):04d}"
        if rng.random() < 0.08:
            number = str(int(number))
        return [g for g in (state, rto, series, number) if g]
    if r < 0.835:  # pre-1989 style, still on vintage vehicles: ABC 1234
        return [_pick(rng, LETTERS, 3), str(rng.randint(1, 9999))]
    if r < 0.875:  # trade certificate: MH 3 TC 58, MH 114 TC 036, MH 05 TC 17 2021
        rto = rng.choice([str(rng.randint(1, 60)), f"{rng.randint(1, 99):02d}", f"{rng.randint(1, 99):02d}", str(rng.randint(100, 180))])
        number = f"{rng.randint(1, 999):0{rng.choice([1, 2, 3, 3, 4])}d}"
        groups = [rng.choice(STATES), rto, rng.choice(["TC", "TC", "TC", "TCL"]), number]
        extra = rng.choice(["", "", f"{rng.randint(1, 99):02d}", str(rng.randint(1, 9)), str(rng.randint(2015, 2032))])
        if extra and sum(map(len, groups)) + len(extra) <= MAX_LEN:
            groups.append(extra)
        return groups
    if r < 0.925:
        return [
            str(rng.randint(21, 29)),
            "BH",
            f"{rng.randint(1, 9999):04d}",
            _pick(rng, LETTERS, rng.choice([1, 2])),
        ]
    if r < 0.935:
        return [str(rng.randint(1, 160)), rng.choice(["CD", "CC", "UN"]), str(rng.randint(1, 999))]
    if r < 0.95:
        return [f"{rng.randint(0, 26):02d}", rng.choice("ABCDEFP"), _pick(rng, DIGITS, 6), rng.choice(LETTERS)]
    # Format-free strings stop the network from hallucinating a "valid" plate.
    s = _pick(rng, ALL_LETTERS + DIGITS * 2, rng.randint(5, 11))
    cut = rng.randint(2, len(s) - 2)
    return [s[:cut], s[cut:]]


def _split_lines(groups, rng):
    """Two-line plates break after the RTO code, inside the series, or before the number."""
    if len(groups) == 4:
        series = groups[2]
        if series.isalpha() and len(series) > 1 and rng.random() < 0.3:  # DL5SA / B2047
            cut = rng.randint(1, len(series) - 1)
            return [[*groups[:2], series[:cut]], [series[cut:], groups[3]]]
        cut = rng.choices([2, 3], [60, 40])[0]
    else:
        cut = 3 if len(groups) == 5 else max(1, len(groups) - 1)
    return [groups[:cut], groups[cut:]]


# --------------------------------------------------------------------- fonts


@functools.lru_cache(maxsize=2)
def font_files(split: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    printed, hand = [], []
    for f in sorted(FONT_DIR.rglob("*.ttf")):
        fam = f.parent.name
        if (fam in HELDOUT_FONTS) != (split == "test"):
            continue
        (hand if fam in HANDWRITTEN else printed).append(str(f))
    return tuple(printed), tuple(hand)


@functools.lru_cache(maxsize=512)
def _font(path: str, weight: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(path, 110)
    if "[" in Path(path).name:
        axes = []
        for ax in font.get_variation_axes():
            lo, hi = ax["minimum"], ax["maximum"]
            is_weight = hi > 200  # wdth axes stop at ~150
            axes.append(min(max(weight, lo), hi) if is_weight else ax["default"])
        font.set_variation_by_axes(axes)
    return font


def _pick_font(rng, split):
    printed, hand = font_files(split)
    if hand and rng.random() < 0.01:  # painted lettering is not legal; keep only a trace
        return _font(rng.choice(hand), 400)
    # Choose family first so families with many weights are not over-represented.
    serif = rng.random() < 0.15
    fams = sorted({f for f in (Path(p).parent.name for p in printed) if (f in SERIF) == serif})
    fam = rng.choice(fams)
    path = rng.choice([p for p in printed if Path(p).parent.name == fam])
    return _font(path, rng.choice([400, 500, 600, 700, 800]))


# --------------------------------------------------------------------- artwork


def _logo(d, box, rng, ink):
    """Maker badge, emblem or sticker that must not be read as characters."""
    x0, y0, x1, y1 = map(int, box)
    fill = rng.choice([(30, 80, 170), (200, 40, 40), (240, 130, 20), (40, 120, 60), (150, 150, 155), (20, 20, 25)])
    shape = rng.choice(["rect", "ellipse", "ring", "poly"])
    if shape == "rect":
        d.rectangle((x0, y0, x1, y1), fill=fill)
    elif shape == "ellipse":
        d.ellipse((x0, y0, x1, y1), fill=fill)
    elif shape == "ring":
        d.ellipse((x0, y0, x1, y1), outline=fill, width=max(2, (y1 - y0) // 9))
    else:
        d.polygon([(rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(5)], fill=fill)
    if rng.random() < 0.6:  # tiny lettering, as in maker logos
        size = max(8, int((y1 - y0) * rng.uniform(0.2, 0.34)))
        f = _font(LEGEND_FONT, 700).font_variant(size=size)
        d.text((x0 + 3, y0 + (y1 - y0) * rng.uniform(0.3, 0.65)), _pick(rng, ALL_LETTERS, rng.randint(2, 5)), font=f, fill=rng.choice([(245, 245, 245), ink]))


def _separator(rng):
    """One separator per line, sometimes a different one in each gap."""
    kinds, weights = ["", " ", "-", ".", "\u00b7", "/"], [28, 48, 9, 6, 7, 2]
    if rng.random() < 0.08:
        return lambda: rng.choice(kinds[1:5])
    one = rng.choices(kinds, weights)[0]
    return lambda: one


def _draw_separator(d, kind, x, top, tall, rng_size):
    """Draw dots, dashes and slashes as shapes, so height and size do not depend on the font."""
    r = tall * rng_size
    if kind == ".":
        y = top + tall - r
    else:
        y = top + tall * 0.5
    if kind in ".\u00b7":
        d.ellipse((x, y - r, x + 2 * r, y + r), fill=255)
        return 2 * r
    if kind == "-":
        d.rectangle((x, y - r * 0.7, x + 3.5 * r, y + r * 0.7), fill=255)
        return 3.5 * r
    d.line((x, top + tall, x + tall * 0.35, top), fill=255, width=max(3, int(r * 1.3)))
    return tall * 0.35


def _line_mask(groups, font, rng, sep) -> np.ndarray:
    """Render one text line to a tight alpha mask, spacing glyphs individually.

    font is a PIL font or a PaintedStyle.
    """
    painted = isinstance(font, PaintedStyle)
    tracking, gap, dot = rng.uniform(0, 18), rng.uniform(15, 55), rng.uniform(0.05, 0.1)
    canvas = Image.new("L", (3000, 260), 0)
    d = ImageDraw.Draw(canvas)
    if painted:
        top, tall = 40, 6 * UNIT
        tracking += rng.uniform(0, 14)
    else:
        box = font.getbbox("H")
        top, tall = 20 + box[1], box[3] - box[1]
    small = rng.randrange(len(groups)) if len(groups) > 1 and rng.random() < 0.06 else -1  # one smaller group
    x = 20.0
    for gi, group in enumerate(groups):
        if gi:
            kind = sep()
            if kind == " ":
                x += gap
            elif kind:
                x += gap / 4 + tracking / 2
                x += _draw_separator(d, kind, x, top, tall, dot) + gap / 4
        start = x
        for ch in group:
            if painted:
                m, pad = font.glyph(ch, rng)
                canvas.paste(255, (int(x), int(top - pad + rng.gauss(0, font.wobble * UNIT))), Image.fromarray(m))
                x += m.shape[1] + tracking
            else:
                d.text((x, 20), ch, font=font, fill=255)
                x += font.getlength(ch) + tracking
        if gi == small:
            part = canvas.crop((int(start), 0, int(x) + 1, 260))
            canvas.paste(0, (int(start), 0, int(x) + 1, 260))
            k = rng.uniform(0.6, 0.85)
            part = part.resize((max(1, int(part.width * k)), int(260 * k)), Image.BILINEAR)
            canvas.paste(part, (int(start), int((top + tall) * (1 - k))))
            x = start + part.width
    arr = np.asarray(canvas)
    ys, xs = np.where(arr > 40)
    return arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _scribble(d, box, rng, ink):
    """Marks that look like a slogan in a regional script: strokes hanging from a head line."""
    x0, y0, x1, y1 = box
    t, step, x = max(1, int((y1 - y0) / 8)), (y1 - y0) * rng.uniform(0.5, 0.8), x0
    if rng.random() < 0.6:
        d.line((x0, y0, x1, y0), fill=ink, width=t)
    while x < x1 - step:
        if rng.random() < 0.85:
            a = rng.uniform(0, 200)
            d.arc((x, y0 + (y1 - y0) * rng.uniform(0, 0.4), x + step, y1), a, a + rng.uniform(150, 330), fill=ink, width=t)
            if rng.random() < 0.5:
                d.line((x + step, y0, x + step, y1), fill=ink, width=t)
        x += step * rng.uniform(1.0, 1.4)


def _slogan(d, x0, x1, y, size, rng, ink):
    """Extra words that are not part of the number."""
    if rng.random() < 0.3:
        return _scribble(d, (x0, y + 2, x1, y + size), rng, ink)
    words = rng.choice(["ALL INDIA PERMIT", "ALL INDIA TOURIST PERMIT", "POLICE", "GOVT OF INDIA", "GOVT. OF INDIA", "TOURIST", "ON DUTY", "GOODS CARRIER",
                        "NATIONAL PERMIT", "TAXI", "PRESS", "ARMY", f"{rng.choice(_PLACES)} {rng.choice(_PLACES)}", _pick(rng, ALL_LETTERS + "  ", rng.randint(5, 16))])
    f = _font(LEGEND_FONT, 700).font_variant(size=int(size))
    d.text((x0 + max(0, x1 - x0 - f.getlength(words)) * rng.random(), y - size * 0.15), words, font=f, fill=ink)


_PLACES = ["KERALA", "TAMILNADU", "KARNATAKA", "GOA", "GUJARAT", "RAJASTHAN", "PUNJAB", "HARYANA", "BIHAR", "ASSAM", "MAHARASHTRA", "ODISHA"]
_BRIGHT = [(200, 35, 30), (20, 110, 60), (30, 70, 160), (240, 240, 240), (235, 120, 30), (60, 160, 200), (25, 25, 28)]


def _cut_shape(d, w, h, rng, colour, line):
    """Plate with cut corners or a scooped top, as on painted trucks."""
    cx, cy = w * rng.uniform(0.04, 0.14), h * rng.uniform(0.1, 0.32)
    which = rng.choice([(1, 1, 1, 1), (0, 0, 1, 1), (1, 1, 0, 0)])
    curved = rng.random() < 0.35
    for on, (x, y, sx, sy) in zip(which, ((0, 0, 1, 1), (w, 0, -1, 1), (w, h, -1, -1), (0, h, 1, -1))):
        if not on:
            continue
        if curved:
            d.ellipse((x - cx, y - cy, x + cx, y + cy), fill=colour, outline=line, width=2)
        else:
            d.polygon([(x, y), (x + sx * cx, y), (x, y + sy * cy)], fill=colour)
            d.line([(x + sx * cx, y), (x, y + sy * cy)], fill=line, width=rng.randint(1, 4))


def render_plate(rng: random.Random, split="train"):
    """Return (flat RGB plate, text, is_two_line)."""
    groups = random_plate(rng)
    text = "".join(groups)
    bg, ink, _ = rng.choices(COLOURS, [c[2] for c in COLOURS])[0]
    if "TC" in groups or "TCL" in groups:  # trade plates are red with white letters
        if rng.random() < 0.85:
            bg, ink = RED, (240, 240, 240)
    painted = rng.random() < (0.45 if bg == YELLOW else 0.04)
    arrow = len(groups) == 4 and len(groups[2]) == 6 and rng.random() < 0.8  # military numbers start with an arrow
    bg = tuple(int(np.clip(c + rng.randint(-22, 14), 0, 255)) for c in bg)
    ink = tuple(int(np.clip(c + rng.randint(-14, 30), 0, 255)) for c in ink)

    two = rng.random() < 0.48
    if two:
        w, h = rng.choice([(400, 200), (408, 240), (380, 230), (340, 220)])
        lines = _split_lines(groups, rng)
    else:
        w, h = rng.choice([(500, 120), (500, 110), (480, 130), (520, 105)])
        lines = [groups]

    img = np.full((h, w, 3), bg, np.uint8)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    left = 8
    line_ink = rng.choice([ink, ink, rng.choice(_BRIGHT)]) if painted else ink
    if rng.random() < (0.35 if painted else 0.02):
        _cut_shape(d, w, h, rng, rng.choice(_BRIGHT), line_ink)
    if rng.random() < 0.75:
        inset, r = rng.randint(2, 7), rng.randint(4, 16)
        d.rounded_rectangle((inset, inset, w - inset, h - inset), r, outline=line_ink, width=rng.randint(1, 4))
        left += inset

    # HSRP furniture: hologram, IND legend and laser serial at the left edge.
    small = _font(LEGEND_FONT, 600)
    if rng.random() < (0.05 if painted or bg == RED else 0.5):
        strip = rng.randint(26, 44)
        if rng.random() < 0.35:
            d.rectangle((left - 2, 6, left + strip, h - 6), fill=(30, 70, 160))
        legend_ink = rng.choice([(40, 80, 170), (90, 120, 180), (225, 225, 230)])
        d.text((left + 3, h * rng.uniform(0.45, 0.65)), "IND", font=small.font_variant(size=rng.randint(13, 20)), fill=legend_ink)
        s = rng.randint(14, 22)
        x0, y0 = left + 5, int(h * rng.uniform(0.12, 0.35))
        d.rectangle((x0, y0, x0 + s, y0 + s), fill=rng.choice([(170, 180, 190), (120, 140, 170), (200, 200, 180)]))
        if not two or rng.random() < 0.5:
            left += strip
    if rng.random() < 0.12:  # dealer name / slogan strip that must be ignored
        legend = _pick(rng, ALL_LETTERS + " ", rng.randint(6, 18))
        d.text((w * rng.uniform(0.15, 0.4), h - rng.randint(13, 17)), legend, font=small.font_variant(size=rng.randint(9, 12)), fill=ink)

    top = 0.0
    if rng.random() < 0.09:  # permit slogan above the number, e.g. ALL INDIA PERMIT
        size = h * rng.uniform(0.09, 0.17)
        _slogan(d, w * 0.12, w * 0.9, rng.randint(5, 9), size, rng, rng.choice([(190, 30, 30), ink]))
        top = size + 4
    bottom = 0.0
    if rng.random() < 0.05:  # owner, dealer or place name below the number
        bottom = h * rng.uniform(0.09, 0.16) + 4
        _slogan(d, w * 0.12, w * 0.9, h - bottom - 4, bottom - 4, rng, rng.choice([(190, 30, 30), ink]))
    if rng.random() < (0.04 if two else 0.1):  # badge left of the number
        side = h * rng.uniform(0.3, 0.45) if two else h * rng.uniform(0.4, 0.6)
        y0 = (h - side) / 2
        _logo(d, (left + 6, y0, left + 6 + side * rng.uniform(0.9, 1.3), y0 + side), rng, ink)
        left += int(side * 1.3) + 12

    alpha = np.zeros((h, w), np.float32)
    if arrow:
        ah, aw, x0, y0 = h * rng.uniform(0.3, 0.55), h * rng.uniform(0.12, 0.2), left + 8, h * 0.5
        d2 = Image.fromarray(np.zeros((h, w), np.uint8))
        q = ImageDraw.Draw(d2)
        q.line((x0 + aw / 2, y0 - ah / 2 + 3, x0 + aw / 2, y0 + ah / 2), fill=255, width=max(2, int(aw * rng.uniform(0.2, 0.35))))
        q.polygon([(x0, y0 - ah * 0.1), (x0 + aw / 2, y0 - ah / 2), (x0 + aw, y0 - ah * 0.1)], fill=255)
        alpha = np.asarray(d2).astype(np.float32) / 255
        left += int(aw) + 14
    font = PaintedStyle(rng) if painted else _pick_font(rng, split)
    sep = _separator(rng)
    pad_y = rng.uniform(0.09, 0.2) * h
    gap_y = rng.uniform(0.04, 0.09) * h if two else 0
    middle = two and rng.random() < 0.06  # words between the two lines, e.g. GOVT. OF INDIA
    if middle:
        gap_y = h * rng.uniform(0.13, 0.19)
    room = h - 2 * pad_y - top - bottom - gap_y * (len(lines) - 1)
    share = [1.0]
    if two:  # often equal lines, sometimes a small first line over a large number
        first = 0.5 if rng.random() < 0.6 else rng.uniform(0.32, 0.5)
        share = [first, 1 - first]
    y = pad_y + top
    slant = rng.uniform(0.12, 0.3) if rng.random() < 0.07 else 0.0
    for ln, part in zip(lines, share):
        line_h = room * part
        m = _line_mask(ln, font, rng, sep)
        if slant:
            mh, mw = m.shape
            m = cv2.warpAffine(m, np.float32([[1, -slant, slant * mh], [0, 1, 0]]), (int(mw + slant * mh) + 1, mh))
        avail = w - left - rng.uniform(10, 26)
        scale = line_h / m.shape[0]
        lw = m.shape[1] * scale * (rng.uniform(1.3, 2.2) if rng.random() < 0.1 else rng.uniform(0.85, 1.3))  # some are very wide
        lw = min(lw, avail)
        if lw < avail * 0.75 and rng.random() < 0.5:
            lw = avail * rng.uniform(0.75, 1.0) if len("".join(ln)) > 3 else lw
        lw, lh = max(8, int(lw)), max(8, int(line_h))
        m = cv2.resize(m, (lw, lh), interpolation=cv2.INTER_AREA)
        x = int(left + (avail - lw) * rng.uniform(0.25, 0.75))
        yy = int(y)
        roi = alpha[yy : yy + lh, x : x + lw]
        roi[:] = np.maximum(roi, m[: roi.shape[0], : roi.shape[1]] / 255.0)
        y += line_h + gap_y
        if two and ln is lines[0]:
            if middle:
                _slogan(d, w * 0.15, w * 0.88, y - gap_y * 0.88, gap_y * 0.72, rng, rng.choice([(190, 30, 30), ink]))
            elif rng.random() < (0.22 if painted else 0.03):  # painted rule between the lines
                d.line((rng.uniform(0, 0.1) * w, y - gap_y / 2, rng.uniform(0.9, 1) * w, y - gap_y / 2), fill=line_ink, width=rng.randint(1, 4))

    out = np.asarray(pil).astype(np.float32)
    if rng.random() < 0.55:  # embossed characters: lit edge + shadow edge
        k = rng.choice([1, 2, 3])
        hi = np.clip(np.roll(alpha, (-k, -k), (0, 1)) - alpha, 0, 1)[..., None]
        lo = np.clip(np.roll(alpha, (k, k), (0, 1)) - alpha, 0, 1)[..., None]
        out = out + hi * rng.uniform(10, 60) - lo * rng.uniform(20, 90)
    ink_layer = np.full((h, w, 3), ink, np.float32)
    if rng.random() < 0.15:  # HSRP hot-stamp film: repeating "INDIA" pattern in the ink
        yy, xx = np.mgrid[0:h, 0:w]
        ink_layer += ((xx + yy) % rng.randint(7, 13) < 3)[..., None] * np.array([10, 35, 75], np.float32) * rng.uniform(0.4, 1.2)
    if rng.random() < (0.22 if painted else 0.02):  # drop shadow or outline in a second colour
        second = np.array(rng.choice(_BRIGHT), np.float32)
        if rng.random() < 0.6:
            halo = np.roll(alpha, (rng.choice([-1, 1]) * rng.randint(2, 5), rng.choice([-1, 1]) * rng.randint(2, 5)), (0, 1))
        else:
            k = rng.randint(1, 3) * 2 + 1
            halo = cv2.dilate(alpha, np.ones((k, k), np.uint8))
        out = out * (1 - halo[..., None]) + second * halo[..., None]
    if rng.random() < (0.1 if painted else 0.005):  # letters shaded with a second colour
        n = cv2.resize(_np(rng).random((max(2, h // 14), max(2, w // 14))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        ink_layer = np.where((n > rng.uniform(0.55, 0.8))[..., None], np.array(rng.choice(_BRIGHT[:3] + _BRIGHT[4:6]), np.float32), ink_layer)
    out = out * (1 - alpha[..., None]) + ink_layer * alpha[..., None]
    if rng.random() < 0.12:  # worn paint
        noise = cv2.resize(_np(rng).random((h // 6, w // 6)).astype(np.float32), (w, h))
        worn = (noise > rng.uniform(0.72, 0.9))[..., None] * alpha[..., None]
        out = out * (1 - worn * 0.7) + np.array(bg, np.float32) * worn * 0.7

    if rng.random() < (0.2 if painted else 0.02):  # flaking paint: hard-edged bare patches
        n = cv2.resize(_np(rng).random((max(3, h // 9), max(3, w // 9))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        out = np.where((n > rng.uniform(0.86, 0.98))[..., None], np.array([rng.randint(70, 210)] * 3, np.float32), out)

    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < (0.12 if painted else 0.01):  # small stickers and flowers around the edge
        for _ in range(rng.randint(3, 10)):
            x, y = rng.choice([(rng.uniform(0, w), rng.choice([rng.uniform(0, 0.1), rng.uniform(0.9, 1)]) * h), (rng.choice([rng.uniform(0, 0.05), rng.uniform(0.95, 1)]) * w, rng.uniform(0, h))])
            cv2.circle(out, (int(x), int(y)), rng.randint(3, max(4, h // 16)), rng.choice(_BRIGHT), -1, cv2.LINE_AA)
    level = rng.random() < 0.12  # screws at mid height, between the groups
    for _ in range(rng.choice([0, 2, 2, 4])):  # mounting screws
        cx = int(w * rng.choice([rng.uniform(0.04, 0.3), rng.uniform(0.7, 0.96)]))
        cy = int(h * (rng.uniform(0.35, 0.65) if level else rng.choice([rng.uniform(0.05, 0.14), rng.uniform(0.86, 0.95)])))
        cv2.circle(out, (cx, cy), rng.randint(3, 7), (rng.randint(40, 190),) * 3, -1, cv2.LINE_AA)
    for _ in range(rng.choice([1, 2]) if rng.random() < (0.3 if painted else 0.05) else 0):  # painted or metal frame
        k = int(h * rng.uniform(0.02, 0.08)) + 1
        out = cv2.copyMakeBorder(out, k, k, k, k, cv2.BORDER_CONSTANT, value=rng.choice(_BRIGHT))
    return out, text, two


# --------------------------------------------------------------------- photo


def _np(rng):
    return np.random.default_rng(rng.getrandbits(32))


def _damage(img, rng):
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if rng.random() < 0.35:  # dirt / dust
        n = cv2.resize(_np(rng).random((rng.randint(3, 14), rng.randint(5, 24))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        a = np.clip((n - rng.uniform(0.5, 0.8)) * 3, 0, 1)[..., None] * rng.uniform(0.2, 0.75)
        out = out * (1 - a) + np.array([120, 100, 75], np.float32) * a
    if rng.random() < 0.3:  # hard shadow edge
        p = np.array([[rng.uniform(-0.2, 1.2) * w, rng.uniform(-0.2, 1.2) * h] for _ in range(3)], np.int32)
        m = np.zeros((h, w), np.float32)
        cv2.fillConvexPoly(m, cv2.convexHull(p), 1.0)
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(1, 12))[..., None]
        out *= 1 - m * rng.uniform(0.25, 0.65)
    if rng.random() < 0.18:  # specular glare
        yy, xx = np.mgrid[0:h, 0:w]
        g = np.exp(-(((xx - rng.uniform(0, w)) / (w * rng.uniform(0.05, 0.25))) ** 2 + ((yy - rng.uniform(0, h)) / (h * rng.uniform(0.1, 0.5))) ** 2))
        out += g[..., None] * rng.uniform(40, 170)
    out = np.clip(out, 0, 255).astype(np.uint8)
    for _ in range(rng.choice([0, 0, 0, 1, 3])):  # scratches
        a = (rng.randint(0, w), rng.randint(0, h))
        b = (a[0] + rng.randint(-90, 90), a[1] + rng.randint(-40, 40))
        cv2.line(out, a, b, (rng.randint(60, 220),) * 3, 1, cv2.LINE_AA)
    return out


def _texture(h, w, rng):
    g = _np(rng)
    n = rng.choice([2, 3, 6, 12])
    base = g.random((n, n + 1, 1)) * rng.uniform(20, 170) + g.random((1, 1, 3)) * 80 + rng.uniform(0, 60)
    return np.clip(cv2.resize(np.repeat(base, 1, 2).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)


def _background(h, w, rng):
    """Vehicle-like surroundings: panels, grille, chrome, lamps, badges, bolts."""
    if rng.random() < 0.25:
        bg = _texture(h, w, rng)
    else:
        paint = np.array([rng.randint(5, 250)] * 3, np.float32) + _np(rng).uniform(-30, 30, 3)
        shade = np.linspace(rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2), h)[:, None, None]
        side = np.linspace(rng.uniform(0.75, 1.15), rng.uniform(0.75, 1.15), w)[None, :, None]
        bg = np.clip(paint * shade * side, 0, 255).astype(np.uint8)
    tilt = rng.uniform(-0.2, 0.2)
    grey = lambda lo=0, hi=255: (rng.randint(lo, hi),) * 3
    bg = np.ascontiguousarray(bg)
    for _ in range(rng.randint(1, 4)):  # panel edges, bumper lips, shadows, chrome strips
        y, t = rng.uniform(-0.1, 1.1) * h, rng.uniform(0.02, 0.3) * h
        q = np.array([[0, y], [w, y + tilt * w], [w, y + tilt * w + t], [0, y + t]], np.int32)
        cv2.fillConvexPoly(bg, q, grey(), cv2.LINE_AA)
        if rng.random() < 0.5:
            cv2.line(bg, tuple(map(int, q[0])), tuple(map(int, q[1])), grey(), rng.randint(1, 3), cv2.LINE_AA)
    if rng.random() < 0.4:  # grille: regular bars that resemble strokes
        step, top, tall = max(5, int(h * rng.uniform(0.04, 0.12))), rng.uniform(-0.2, 0.9) * h, rng.uniform(0.15, 0.5) * h
        c, vertical = grey(), rng.random() < 0.4
        for k in range(int((w if vertical else tall) / step) + 1):
            if vertical:
                cv2.line(bg, (k * step, int(top)), (k * step, int(top + tall)), c, max(1, step // 3), cv2.LINE_AA)
            else:
                cv2.line(bg, (0, int(top + k * step)), (w, int(top + k * step + tilt * w)), c, max(1, step // 3), cv2.LINE_AA)
    for _ in range(rng.choice([0, 0, 1, 2])):  # lamps and reflectors
        c = (int(rng.uniform(0, 1) * w), int(rng.uniform(0, 1) * h))
        ax = (int(rng.uniform(0.04, 0.2) * w), int(rng.uniform(0.06, 0.25) * h))
        cv2.ellipse(bg, c, ax, rng.uniform(0, 180), 0, 360, rng.choice([(170, 25, 25), (230, 140, 30), (225, 225, 225)]), -1, cv2.LINE_AA)
    for _ in range(rng.choice([0, 1, 3])):  # bolts
        cv2.circle(bg, (rng.randint(0, w), rng.randint(0, h)), rng.randint(2, max(3, h // 30)), grey(), -1, cv2.LINE_AA)
    if rng.random() < 0.3:  # model badge or bumper sticker: real letters that are not the number
        pil = Image.fromarray(bg)
        font = _font(LEGEND_FONT, 700).font_variant(size=max(8, int(h * rng.uniform(0.06, 0.15))))
        at = (rng.uniform(0, 0.8) * w, rng.choice([rng.uniform(-0.02, 0.14), rng.uniform(0.84, 0.96)]) * h)
        ImageDraw.Draw(pil).text(at, _pick(rng, ALL_LETTERS + DIGITS, rng.randint(2, 8)), font=font, fill=grey())
        bg = np.array(pil)
    k = rng.choice([0, 0, 1, 2, 4])
    return cv2.GaussianBlur(bg, (0, 0), k) if k else bg


def sample_pose(rng):
    """Yaw, pitch, roll in degrees: mostly front-on or slightly from the side."""
    r = rng.random()
    if r < 0.38:
        return rng.gauss(0, 10), rng.gauss(0, 8), rng.gauss(0, 4)
    if r < 0.88:
        return rng.uniform(-45, 45), rng.uniform(-32, 32), rng.uniform(-22, 22)
    if r < 0.98:
        return rng.uniform(-65, 65), rng.uniform(-45, 45), rng.uniform(-35, 35)
    return rng.uniform(-40, 40), rng.uniform(-30, 30), rng.uniform(-180, 180)


def _project(w, h, yaw, pitch, roll, dist):
    y, p, r = map(math.radians, (yaw, pitch, roll))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    pts = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]], np.float64) / 2
    pts = pts @ (rz @ rx @ ry).T
    z = pts[:, 2] + dist * w
    return (pts[:, :2] * (dist * w / z)[:, None]).astype(np.float32)


def photograph(plate, rng, pose):
    """Place the plate in 3D, crop its bounding box loosely, degrade it."""
    h, w = plate.shape[:2]
    quad = _project(w, h, *pose, dist=rng.uniform(1.5, 6))
    lo, hi = quad.min(0), quad.max(0)
    size = np.maximum(hi - lo, 8)
    # Crops are usually loose, with some vehicle around the plate, but may be tight.
    loose = rng.choices([0.12, 0.3, 0.55, 0.8], [30, 35, 27, 8])[0]
    m = np.array([[rng.uniform(-0.02, loose) for _ in range(2)] for _ in range(2)])
    plate_w = size[0]
    lo, hi = lo - m[0] * size, hi + m[1] * size
    size = hi - lo
    # Effective sensor resolution: simulates near and distant vehicles.
    target_w = rng.choices([rng.uniform(48, 90), rng.uniform(90, 200), rng.uniform(200, 340)], [22, 48, 30])[0]
    s = target_w / plate_w  # resolution is set by the plate, not by the crop
    cw, ch = max(16, int(size[0] * s)), max(14, int(size[1] * s))
    H = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), ((quad - lo) * s).astype(np.float32))
    ss = 2  # supersample to avoid aliasing on strong minification
    S = np.diag([ss, ss, 1.0])
    big = (cw * ss, ch * ss)
    fg = cv2.warpPerspective(plate, S @ H, big, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), S @ H, big)
    bg = _background(big[1], big[0], rng)
    a = mask[..., None].astype(np.float32) / 255
    img = cv2.resize((fg * a + bg * (1 - a)).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_AREA)

    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    unit = plate_w * s / 200  # blur strength relative to plate size
    if rng.random() < 0.35:  # motion blur
        k = max(3, int(rng.uniform(2, 11) * unit)) | 1
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-3))
    if rng.random() < 0.45:
        img = cv2.GaussianBlur(img, (0, 0), max(0.2, rng.uniform(0.3, 2.4) * unit))
    x = img.astype(np.float32) / 255
    x = np.clip(x, 0, 1) ** rng.uniform(0.55, 1.9)
    x = (x - 0.5) * rng.uniform(0.45, 1.2) + 0.5 + rng.uniform(-0.22, 0.18)
    if rng.random() < 0.6:
        x = x + _np(rng).normal(0, rng.uniform(0.005, 0.075), x.shape)
    img = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.6:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(22, 92)])[1], cv2.IMREAD_GRAYSCALE)
    return img


def preprocess(img: np.ndarray) -> np.ndarray:
    """Any crop (gray or BGR uint8) -> IMG_H x IMG_W uint8. Mirror this on device."""
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    shrink = img.shape[1] > IMG_W and img.shape[0] > IMG_H
    return cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def generate(seed: int, split="train", pose=None):
    """Deterministic sample: (IMG_H x IMG_W uint8, text, meta)."""
    rng = random.Random(f"{split}-{seed}")
    plate, text, two = render_plate(rng, split)
    pose = pose or sample_pose(rng)
    img = photograph(_damage(plate, rng), rng, pose)
    return preprocess(img), text, {"two_line": two, "pose": pose, "src_w": img.shape[1]}
