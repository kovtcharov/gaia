# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Read a highlighted row from pixels when a grid exposes only its window."""

import re

from gaia.computer.errors import ComputerError

from . import spreadsheet, visual

_UNCLEAR = (
    "I couldn't read the selected row clearly. Show the headings and the full cells."
)


def _axes(frame, bar, bounds):
    """Find the selected column band and row gutter without assuming a heading row."""
    top, bottom, left, right = bounds
    px = frame.load()
    accent = px[right - 1, (top + bottom) // 2]
    start = bar[3]
    bands = [
        (a + start, b + start)
        for a, b in spreadsheet._runs(
            # The first row can touch the header. Terminate the final
            # band explicitly at the selection without sampling its edge.
            y < top and px[left + 7, y] == px[right - 7, y] == accent
            for y in range(start, min(top + 1, start + 120))
        )
        if 10 <= b - a <= 70
    ]
    if len(bands) != 1:
        raise ComputerError(_UNCLEAR)
    a, b = bands[0]
    gutter = [
        (lo, hi)
        for lo, hi in spreadsheet._runs(
            x < left and px[x, top + 3] == accent for x in range(min(160, left + 1))
        )
        if hi - lo >= 18
    ]
    if len(gutter) != 1:
        raise ComputerError(_UNCLEAR)
    lo, hi = gutter[0]
    if abs(hi - left) <= 3:
        hi = left + 1
    return a, b, lo, hi


def cell_boxes(frame, bar, bounds):
    """Crop the row label, column label and cell, including on the first row."""
    top, bottom, left, right = bounds
    a, b, lo, hi = _axes(frame, bar, bounds)
    return [
        (lo + 2, top + 3, hi - 3, bottom - 3),
        (left + 7, a + 2, right - 7, b - 2),
        (left + 3, top + 3, right - 3, bottom - 3),
    ]


def _grid(frame, bar, bounds):
    """Intersect the selected row and column with the visible header dividers."""
    top, bottom, left, right = bounds
    px = frame.load()
    a, b, lo, hi = _axes(frame, bar, bounds)
    if b + 9 >= top:
        raise ComputerError(_UNCLEAR)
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


def _glyphs(frame, boxes, height):
    """Normalize unclipped ink at one scale, retaining the original tile index."""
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
    return words


def read_cell(frame, boxes, height):
    """Keep the address and value on one OCR line, separated by a measured gap."""
    from PIL import Image

    words = _glyphs(frame, boxes, height)
    if len(words) != 3:
        raise ComputerError(_UNCLEAR)
    # Windows OCR can discard an isolated digit or letter. Present the
    # original column and row glyphs in address order, never retyping them.
    (_, row), (_, col), (_, value) = words
    col_end = height + col.width
    row_start = col_end + round(height * 0.53)
    row_end = row_start + row.width
    value_start = row_end + round(height * 0.6)
    image = Image.new("RGB", (value_start + value.width + height, 3 * height), "white")
    image.paste(col, (height, height))
    image.paste(row, (row_start, height))
    image.paste(value, (value_start, height))
    lines, size = visual._lines(image)
    scale = image.width / size[0]
    limits = [(col_end + row_start) / 2, (row_end + value_start) / 2]
    slots = [[], [], []]
    for line in lines:
        for text, rect in line:
            left, right = rect.x * scale, (rect.x + rect.width) * scale
            if any(left < boundary < right for boundary in limits):
                raise ComputerError(_UNCLEAR)
            index = sum(left >= boundary for boundary in limits)
            slots[index].append((left, right, text))

    # An OCR token must cover its own tile. A merged address can misread
    # the first digit as a column letter, even when both scales agree.
    for items, start, tile in zip(
        slots, (height, row_start, value_start), (col, row, value)
    ):
        items.sort()
        end = start + tile.width
        if (
            not items
            or items[0][0] > start + height / 5
            or items[-1][1] < end - height / 5
        ):
            raise ComputerError(_UNCLEAR)
        for a, b in zip(items, items[1:]):
            left = max(0, round(a[1] - start) + 1)
            right = min(tile.width, round(b[0] - start) - 1)
            if (
                left < right
                and tile.crop((left, 0, right, height)).getextrema()[0] < 160
            ):
                raise ComputerError(_UNCLEAR)
    col_text, row_text, amount = (" ".join(w[2] for w in slot) for slot in slots)
    if not re.fullmatch(r"[A-Za-z]{1,3}", col_text) or not re.fullmatch(
        r"[1-9][0-9]{0,6}", row_text
    ):
        raise ComputerError(_UNCLEAR)
    return row_text, col_text.upper(), amount


def _read(frame, boxes, height):
    """Space out neighbouring cells so OCR cannot join a number to the next field."""
    from PIL import Image

    words = _glyphs(frame, boxes, height)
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
