# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Read a highlighted row from pixels when a grid exposes only its window."""

import re

from gaia.computer.errors import ComputerError

from . import spreadsheet, visual

_UNCLEAR = (
    "I couldn't read the selected row clearly. Show the headings and the full cells."
)


def _grid(frame, bar, bounds):
    """Intersect the selected row and column with the visible header dividers."""
    top, bottom, left, right = bounds
    px = frame.load()
    accent = px[right - 1, (top + bottom) // 2]
    start = bar[3]
    bands = [
        (a + start, b + start)
        for a, b in spreadsheet._runs(
            px[left + 7, y] == px[right - 7, y] == accent
            for y in range(start, min(top, start + 120))
        )
        if 10 <= b - a <= 70
    ]
    if len(bands) != 1:
        raise ComputerError(_UNCLEAR)
    a, b = bands[0]
    gutter = [
        (lo, hi)
        for lo, hi in spreadsheet._runs(
            px[x, top + 3] == accent for x in range(min(160, left))
        )
        if hi - lo >= 18
    ]
    if len(gutter) != 1 or b + 9 >= top:
        raise ComputerError(_UNCLEAR)
    lo, hi = gutter[0]
    if abs(hi - left) <= 3:
        hi = left + 1
    background = px[lo + 3, b + 3]
    end = b + 4
    while end < top and px[lo + 3, end] == background:
        end += 1
    if not 12 <= end - b <= 145:
        raise ComputerError(_UNCLEAR)

    # The selected column replaces its two dividers with the accent colour.
    ink = px[left + 7, b]
    edges = {hi, left + 1, right - 2}
    for x in range(hi + 4, frame.width - 1):
        if left - 2 <= x <= right + 2:
            continue
        if all(px[x, y] == ink for y in range(a + 2, b - 2)):
            edges.add(x)
    ordered = sorted(edges)
    # A heading can still be readable even though its right divider is
    # beyond the viewport. A partial column with ink makes uniqueness
    # unprovable. A flat vertical window border has no variation down it.
    if any(
        px[x, y] != px[x, b + 2]
        for x in range(ordered[-1] + 1, frame.width)
        for y in range(b + 3, end - 1)
    ):
        raise ComputerError(_UNCLEAR)
    columns = list(zip(ordered, ordered[1:]))
    if not 1 <= len(columns) <= 32 or any(j - i < 12 for i, j in columns):
        raise ComputerError(_UNCLEAR)
    boxes = [
        (lo + 2, b + 2, hi - 3, end - 1),
        (lo + 2, top + 3, hi - 3, bottom - 3),
        (left + 7, a + 2, right - 7, b - 2),
    ]
    for i, j in columns:
        # The header background can extend one pixel beyond its column.
        # Exclude only a solid, full-height divider, never part of a glyph.
        x = i + 1
        if px[x, b + 2] != px[x + 1, b + 2] and all(
            px[x, y] == px[x, b + 2] for y in range(b + 3, end - 1)
        ):
            x += 1
        boxes.append((x, b + 2, j - 1, end - 1))
    return boxes, columns


def _read(frame, boxes, height):
    """Space out neighbouring cells so OCR cannot join a number to the next field."""
    from PIL import Image, ImageChops, ImageOps, ImageStat

    words = []
    for index, box in enumerate(boxes):
        tile = frame.crop(box).convert("L")
        bg = Image.new("L", tile.size, ImageStat.Stat(tile).median[0])
        mask = ImageChops.difference(tile, bg)
        bounds = mask.point(lambda v: 255 if v >= 50 else 0).getbbox()
        if not bounds:
            continue
        x, y, r, b = bounds
        if x == 0 or r == tile.width or y == 0 or b == tile.height:
            raise ComputerError(_UNCLEAR)
        glyphs = ImageOps.invert(ImageOps.autocontrast(mask.crop(bounds)))
        width = round(glyphs.width * height / glyphs.height)
        if not 1 <= width <= 1200:
            raise ComputerError(_UNCLEAR)
        words.append((index, glyphs.resize((width, height))))
    if not words:
        raise ComputerError(_UNCLEAR)
    step = height * 3
    width = max(word.width for _, word in words) + 2 * height
    image = Image.new("RGB", (width, step * len(words)), "white")
    for i, (_, word) in enumerate(words):
        image.paste(word, ((width - word.width) // 2, i * step + height))
    lines, size = visual._lines(image)
    output = [[] for _ in boxes]
    for line in lines:
        for text, rect in line:
            slot = int((rect.y + rect.height / 2) * image.height / size[1] / step)
            if not 0 <= slot < len(words):
                raise ComputerError(_UNCLEAR)
            output[words[slot][0]].append(text)
    # An unrecognised inked heading could be a duplicate of the requested
    # name. Empty tiles are distinct from unreadable tiles.
    if any(not output[index] for index, _ in words):
        raise ComputerError(_UNCLEAR)
    return [" ".join(parts) for parts in output]


def visible_row(image, bar, bounds, names, height, resolve):
    """Resolve only requested headings. A blank OCR result is not a blank cell."""
    boxes, columns = _grid(image, bar, bounds)
    heading, row, column, *labels = _read(image, boxes, height)
    if heading != "1" or row == "1" or not re.fullmatch(r"[1-9][0-9]{0,6}", row):
        raise ComputerError(_UNCLEAR)
    fields = resolve(dict(enumerate(labels)), names)
    top, bottom, left, right = bounds
    cells = []
    for index in fields:
        start, end = columns[index]
        # The selected column adds a border inside both grid lines.
        # Keep the last background pixel on all other columns.
        if end in (left + 1, right - 2):
            end -= 1
        cells.append((start + 2, top + 3, end, bottom - 3))
    values = _read(image, cells, height)
    if not all(values):
        raise ComputerError(_UNCLEAR)
    if not re.fullmatch(r"[a-zA-Z]{1,3}", column):
        raise ComputerError(_UNCLEAR)
    return column.upper(), row, fields, dict(zip(fields, values))
