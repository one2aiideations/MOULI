#!/usr/bin/env python3
"""Builds the pixel-font glyph atlases (the Classic look) from VT323 by Peter Hull.

Usage: gen_pixel_fonts.py <VT323-Regular.ttf> <output folder>

VT323 comes from https://github.com/google/fonts (ofl/vt323), SIL Open Font License 1.1; see
OFL-VT323.txt. Requires Pillow. At 20 pixels VT323's design grid is exactly one screen pixel per
design pixel (advance 8), so the glyphs are drawn without smoothing and stay crisp. Same file
format as gen_fonts.py. The medium face is the regular one drawn twice, one pixel apart (faux
bold). The monospace face centres the 8-pixel glyphs in the 10 by 22 cell. VT323 has no arrows or
tick mark, so those few are drawn here as small pixel pictures.
"""
import struct
import sys

from PIL import Image, ImageDraw, ImageFont

SIZE = 20
CHARS = (
    [chr(c) for c in range(0x20, 0x7F)]
    + [chr(c) for c in range(0xA0, 0x100)]
    + list("–—‘’“”•…€")
)

# Hand-drawn pictures: (rows, left, top above the baseline).
PICTURES = {
    "←": (["...X....", "..X.....", ".X......", "XXXXXXXX", ".X......", "..X.....", "...X...."], 0, 8),
    "→": (["....X...", ".....X..", "......X.", "XXXXXXXX", "......X.", ".....X..", "....X..."], 0, 8),
    "↑": (["...X...", "..XXX..", ".X.X.X.", "X..X..X", "...X...", "...X...", "...X...", "...X..."], 0, 11),
    "↓": (["...X...", "...X...", "...X...", "...X...", "X..X..X", ".X.X.X.", "..XXX..", "...X..."], 0, 10),
    "✓": ([".......X", "......XX", "X....XX.", "XX..XX..", ".XXXX...", "..XX....", "...X...."], 0, 9),
}


def picture(rows):
    w, h = len(rows[0]), len(rows)
    data = bytes(255 if c == "X" else 0 for r in rows for c in r)
    return w, h, data


def build(path, mode):
    font = ImageFont.truetype(path, SIZE)
    notdef = bytes(font.getmask("￿", mode="L"))
    asc, desc = font.getmetrics()
    glyphs = []
    blob = bytearray()

    def add(cp, adv, left, top, w, h, data):
        glyphs.append((cp, adv, left, top, w, h, len(blob)))
        blob.extend(data)

    chars = sorted(set(CHARS) | set(PICTURES), key=ord)
    for ch in chars:
        if ch in PICTURES:
            rows, pleft, ptop = PICTURES[ch]
            w, h, data = picture(rows)
            if mode == "mono":
                add(ord(ch), 10, 1 + pleft, ptop, w, h, data)
            else:
                add(ord(ch), 9 if mode == "bold" else 8, pleft, ptop, w, h, data)
            continue
        if ch != " " and bytes(font.getmask(ch, mode="L")) == notdef:
            continue  # VT323 has no glyph for it
        left, top, right, bottom = font.getbbox(ch, anchor="ls")
        w, h = right - left, bottom - top
        data = b""
        if ch != " " and w > 0 and h > 0:
            extra = 1 if mode == "bold" else 0
            im = Image.new("L", (w + extra, h), 0)
            d = ImageDraw.Draw(im)
            d.fontmode = "1"
            d.text((-left, -top), ch, font=font, fill=255, anchor="ls")
            if extra:
                d.text((-left + 1, -top), ch, font=font, fill=255, anchor="ls")
            w += extra
            data = im.tobytes()
        else:
            w = h = 0
        if mode == "mono":
            add(ord(ch), 10, left + 1, -top, w, h, data)
        else:
            add(ord(ch), 8 + (1 if mode == "bold" else 0), left, -top, w, h, data)
    if mode == "mono":
        ascent, line, cell = asc + 1, 22, 10
    else:
        ascent, line, cell = asc, asc + desc, 8 + (1 if mode == "bold" else 0)
    head = b"MFN1" + struct.pack("<BbBBH", SIZE, ascent, line, cell, len(glyphs))
    table = b"".join(struct.pack("<IBbbBBI", *g) for g in glyphs)
    return head + table + bytes(blob), len(glyphs), ascent, line, cell


def main():
    ttf, out = sys.argv[1:3]
    for name, mode in (("px_ui", "regular"), ("px_ui_medium", "bold"), ("px_mono", "mono")):
        data, n, asc, line, cell = build(ttf, mode)
        with open(f"{out}/{name}.bin", "wb") as f:
            f.write(data)
        print(f"{name}: {n} glyphs, ascent {asc}, line {line}, cell {cell}, {len(data)} bytes")


main()
