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
        if not 12 <= step <= 48 or top < step:
            continue
        expected = range(ys[0], ys[-1] + 1, step)
        if any(y not in expected for y in ys):
            continue
        gaps = sorted(set(expected).difference(ys))
        # A selected first cell can cover its top and bottom rules. Verify
        # both continuations before using the undisturbed rows for the edges.
        if gaps and (len(gaps) != 2 or gaps[1] - gaps[0] != step):
            continue
        edges = [left]
        for x in range(left + 1, right - 1):
            if all(px[x, y - step // 2] == shade for y in ys):
                edges.append(x)
        if gaps and (
            len(edges) < 2
            or not all(
                any(
                    r == right
                    and color == shade
                    and abs(l - edges[1]) <= 5
                    and y in rows
                    for (l, r, color), rows in rules.items()
                )
                for y in gaps
            )
        ):
            continue
        if len(edges) >= 5 and all(
            24 <= b - a <= 600 for a, b in zip(edges, edges[1:])
        ):
            candidates.append((edges, top, step, len(expected)))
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


def _phrase(cell, words):
    """Require a single line with no unrecognized ink between or beyond words."""
    ink = cell.convert("L").point(lambda p: 255 if p < 180 else 0)
    bounds = ink.getbbox()
    if not bounds or bounds[0] == 0 or bounds[2] == cell.width:
        return ""
    for start, end, _ in words:
        if start < 0 or end > cell.width or end <= start:
            return ""
        ink.paste(0, (round(start) - 1, 0, round(end) + 1, cell.height))
    if ink.getbbox():
        return ""
    return " ".join(value for _, _, value in sorted(words))


def _column(image, edges, top, step, count, index, factor, *, cleaned=False):
    left, right = edges[index : index + 2]
    pad = round(step * (0.8 if factor == 2 else 0.6))
    x = max(0, left - pad)
    tile = image.crop((x, top + 1, min(image.width, right + pad), top + count * step))
    # Neighboring fragments can skew Windows OCR's word coordinates.
    if index:
        tile.paste("white", (0, 0, left - x + 1, tile.height))
        tile.paste("white", (right - x, 0, tile.width, tile.height))
    lines, (w, h) = visual._lines(
        tile.resize((tile.width * factor, tile.height * factor))
    )
    rows = [[] for _ in range(count)]
    line_ids = [set() for _ in rows]
    for line_id, line in enumerate(lines):
        for value, box in line:
            cx = x + (box.x + box.width / 2) * tile.width / w
            cy = 1 + (box.y + box.height / 2) * tile.height / h
            if not left < cx < right:
                continue
            n = int(cy // step)
            if not 0 <= n < count or abs(cy - (n + 0.5) * step) > 0.28 * step:
                raise ComputerError("Text crosses a grid line. Zoom in on the row.")
            start = x + box.x * tile.width / w - left - 1
            rows[n].append((start, start + box.width * tile.width / w, value))
            line_ids[n].add(line_id)
    values = []
    for n, words in enumerate(rows):
        if not words or len(line_ids[n]) != 1:
            values.append("")
        elif not index and not cleaned and len(words) == 1:
            values.append(words[0][2])
        else:
            y = top + n * step
            cell = image.crop((left + 1, y + 1, right, y + step))
            values.append(_phrase(cell, words))
    return values


def _underlined_code(image, edges, top, step, count, index, row):
    """Retry a blank OCR result only for a red wavy underline on white."""
    # Windows OCR can skew short words in tall strips. Keep nearby baseline
    # context while bounding the retry independently of the window height.
    local_count = min(count, 20)
    first = max(0, min(row - local_count // 2, count - local_count))
    top += first * step
    row -= first
    count = local_count
    left, right = edges[index : index + 2]
    pad = round(step * 0.8)
    x = max(0, left - pad)
    strip = image.crop((x, top, min(image.width, right + pad), top + count * step))
    bounds = [left - x, right - x]
    pixels = strip.load()
    bottom = (row + 1) * step
    band = range(bottom - step // 4, bottom)
    marks = defaultdict(list)
    for u in range(bounds[0] + 1, bounds[1]):
        if pixels[u, bottom - 1] != (255, 255, 255):
            return ""
        for v in band:
            r, g, b = pixels[u, v]
            if r == 255 and b <= g < 255:
                marks[u].append(v)
    # Expect a continuous, thin wave with several alternating crests and
    # troughs. Leave straight lines, colored text and isolated marks alone.
    if len(marks) < step or max(marks) - min(marks) + 1 != len(marks):
        return ""
    depths = [max(vs) for vs in marks.values()]
    if max(depths) - min(depths) < 2 or max(map(len, marks.values())) > 3:
        return ""
    turns = [a < b for a, b in zip(depths, depths[1:]) if a != b]
    if sum(a != b for a, b in zip(turns, turns[1:])) < 3:
        return ""
    for u, vs in marks.items():
        for v in vs:
            pixels[u, v] = (255, 255, 255)
    a, b = [
        _column(strip, bounds, 0, step, count, 0, f, cleaned=True)[row] for f in (1, 2)
    ]
    return a if a == b and re.fullmatch(r"[A-Z]{2,12}", a) else ""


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
        results.append((n, ids[n], value))
    if results[0] != results[1]:
        raise ComputerError("The two cell readings disagree. Zoom in on the table.")
    row, record, value = results[0]
    if not value:
        value = _underlined_code(image, edges, top, step, count, index, row)
    if len(value) > 64 or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9.,/-]*(?: [a-zA-Z0-9][a-zA-Z0-9.,/-]*){0,7}", value
    ):
        raise ComputerError(
            "I found the row, but couldn't read the cell reliably. Zoom in on the table."
        )
    return f"Record {record} · column {col} · {value}"
