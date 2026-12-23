# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Read a bounded visible grid from window pixels without opening its file."""

import re
from collections import Counter, defaultdict

from gaia.computer.errors import ComputerError

from . import visual


def _grid(image):
    """Require repeated horizontal rules and continuous vertical separators."""
    from PIL import Image

    w, h = image.size
    if not (300 <= w <= 6400 and 100 <= h <= 2400):
        return None
    gray = image.convert("L")
    samples = gray.resize((32, h), Image.Resampling.NEAREST).tobytes()
    rules = defaultdict(list)
    for y in range(1, h - 1):
        i = y * 32
        shade, count = Counter(samples[i : i + 32]).most_common(1)[0]
        if (
            count < 12
            or samples[i - 32 : i].count(shade) >= count // 2
            or samples[i + 32 : i + 64].count(shade) >= count // 2
        ):
            continue
        line = gray.crop((0, y, w, y + 1)).tobytes()
        for m in re.finditer(re.escape(bytes([shade])) + b"{240,}", line):
            rules[m.start(), m.end(), shade].append(y)
    candidates = []
    px = gray.load()
    for (left, right, shade), ys in rules.items():
        if len(ys) < 5:
            continue
        step = ys[1] - ys[0]
        top = ys[0] - step
        if (
            not 12 <= step <= 48
            or top < step
            or any(b - a != step for a, b in zip(ys, ys[1:]))
        ):
            continue
        edges = [left]
        for x in range(left + 1, right - 1):
            if all(px[x, y - step // 2] == shade for y in ys):
                edges.append(x)
        if len(edges) >= 5 and all(
            24 <= b - a <= 600 for a, b in zip(edges, edges[1:])
        ):
            candidates.append((edges, top, step, len(ys)))
    return candidates[0] if len(candidates) == 1 else None


def _letters(image, edges, top, step, index):
    """Pack widely spaced glyphs together so OCR can verify column order."""
    from PIL import Image, ImageOps

    count = min(len(edges) - 1, max(9, index + 1))
    width = round(step * 0.85)
    tile = Image.new(
        "RGB",
        (width * count + 16, step + 6),
        image.getpixel((edges[1] + 3, top - step // 2)),
    )
    for i in range(count):
        x = (edges[i] + edges[i + 1]) // 2 - width // 2
        tile.paste(image.crop((x, top - step + 3, x + width, top)), (8 + i * width, 4))
    if tile.convert("L").getpixel((0, 0)) < 128:
        tile = ImageOps.invert(tile)
    lines, _ = visual._lines(tile.resize((tile.width * 2, tile.height * 2)))
    return (
        "".join(v for row in lines for v, _ in row)
        == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:count]
    )


def _column(image, edges, top, step, count, index, factor):
    left, right = edges[index : index + 2]
    pad = round(step * (0.8 if factor == 2 else 0.6))
    x = max(0, left - pad)
    tile = image.crop((x, top + 1, min(image.width, right + pad), top + count * step))
    lines, (w, h) = visual._lines(
        tile.resize((tile.width * factor, tile.height * factor))
    )
    rows = [[] for _ in range(count)]
    for line in lines:
        for value, box in line:
            cx = x + (box.x + box.width / 2) * tile.width / w
            cy = 1 + (box.y + box.height / 2) * tile.height / h
            if not left < cx < right:
                continue
            n = int(cy // step)
            if not 0 <= n < count or abs(cy - (n + 0.5) * step) > 0.28 * step:
                raise ComputerError("Text crosses a grid line. Zoom in on the row.")
            rows[n].append((cx, value))
    return [" ".join(value for _, value in sorted(row)) for row in rows]


def read(image, question):
    """Only answer a single lettered column for a visible first-column key."""
    if "column" not in question.casefold():
        return None
    columns = re.findall(r"\bcolumn +([a-z])\b", question, re.I)
    keys = re.findall(
        r"\b(?:record|item|ticket|request|sku|order|invoice)(?: id)? +#?([a-z0-9-]{4,24})\b",
        question,
        re.I,
    )
    if not columns or not keys:
        return None
    if len(columns) != 1 or len(keys) != 1 or not any(c.isdigit() for c in keys[0]):
        raise ComputerError("Specify one column and one visible record ID.")
    key = keys[0]
    col = columns[0].upper()
    index = ord(col) - ord("A")
    failure = "I couldn't verify the grid. Show the column letters and complete row."
    image = image.convert("RGB") if image.mode != "RGB" else image
    grid = _grid(image)
    if not grid:
        raise ComputerError(failure)
    edges, top, step, count = grid
    if index + 1 >= len(edges) or not _letters(image, edges, top, step, index):
        raise ComputerError(failure)
    results = []
    for factor in (2, 3):
        ids = _column(image, edges, top, step, count, 0, factor)
        matches = [i for i, v in enumerate(ids) if v.casefold() == key.casefold()]
        if len(matches) != 1 or not all(
            re.fullmatch(r"[a-zA-Z0-9-]{1,32}", v) for v in ids
        ):
            raise ComputerError(
                "I couldn't verify a unique ID in the visible first column."
            )
        n = matches[0]
        value = (
            _column(image, edges, top, step, count, index, factor)[n]
            if index
            else ids[n]
        )
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.,/-]{0,63}", value):
            raise ComputerError(
                "I found the row, but couldn't read the cell reliably. Zoom in on the table."
            )
        results.append((n, ids[n], value))
    if results[0] != results[1]:
        raise ComputerError("The two cell readings disagree. Zoom in on the table.")
    _, record, value = results[0]
    return f"Record {record} · column {col} · {value}"
