# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Ground a short integer adjustment in a visible pair of stepper arrows."""

import re
import time

from gaia.computer.errors import ComputerError

from . import visual


def _arrow(tile, right):
    """Require a compact chevron pointing outwards, not just a bright mark."""
    w, h = tile.size
    base = tile.getpixel((w // 2, 0))
    rows = []
    for y in range(h):
        xs = [x for x in range(w) if abs(tile.getpixel((x, y)) - base) >= 55]
        if xs:
            if len(xs) > w // 2 or max(xs) - min(xs) > w // 2:
                return None
            rows.append((y, sum(xs) / len(xs)))
    if not 4 <= len(rows) <= h * 0.8 or rows[-1][0] - rows[0][0] + 1 != len(rows):
        return None
    middle = rows[len(rows) // 2][1]
    direction = 1 if right else -1
    if min(direction * (middle - row[1]) for row in (rows[0], rows[-1])) < 1:
        return None
    return round(sum(x for _, x in rows) / len(rows))


def read(frame, origin, label, *, arrows=False):
    """Read the number and measure the control next to a verified label."""
    l, t, r, b = label
    x, y = r - origin[0], (t + b) // 2 - origin[1]
    h = b - t
    if not (7 <= h <= 35 and 0 < x < frame.width and h < y < frame.height - h):
        return None
    gray = frame.convert("L")

    # The top and bottom interior scanlines must agree about the side edges.
    def edges(row):
        line = [gray.getpixel((i, row)) for i in range(x, min(frame.width, x + 22 * h))]
        if len(line) < 4 * h:
            return None
        base = line[0]
        spans = [i for i, v in enumerate(line) if abs(v - base) >= 13]
        if not spans:
            return None
        left = spans[0]
        right = next(
            (j for j in range(left + 1, len(line)) if abs(line[j] - base) < 13), 0
        )
        if 1 <= left <= 3 * h and 4 * h <= right - left <= 18 * h:
            return x + left, x + right
        return None

    pad = round(h * 0.60)
    bounds = edges(y - pad)
    if not bounds or edges(y + pad - 1) != bounds:
        return None
    left, right = bounds
    # Include the caption for OCR context. Isolated single digits often
    # disappear from Windows OCR. Only count words inside the value area.
    start = max(0, l - origin[0] - h)
    value = None
    for margin in (round(1.45 * h), h):
        tile = frame.crop((start, y - margin, right - h, y + margin))
        lines, (width, height) = visual._lines(tile)
        words = [
            (v, box)
            for row in lines
            for v, box in row
            if left + h
            < start + (box.x + box.width / 2) * tile.width / width
            < right - h
        ]
        if not words:
            continue
        if len(words) != 1:
            return None
        value, box = words[0]
        if (
            not re.fullmatch(r"0|[1-9][0-9]{0,2}", value)
            or abs(
                start
                + (box.x + box.width / 2) * tile.width / width
                - (left + right) / 2
            )
            > h / 2
            or abs(box.y + box.height / 2 - height / 2) > 0.22 * height
        ):
            return None
        break
    if value is None:
        return None
    if arrows:
        for start, side in ((left, False), (right - h, True)):
            if _arrow(gray.crop((start, y - pad, start + h, y + pad)), side) is None:
                return None
    return int(value), (left + origin[0], y + origin[1], right + origin[0])


def locate(frame, origin, query):
    """A tooltip can repeat the caption. Require one caption beside a number."""
    lines, scaled = visual._lines(frame)
    labels = []
    for line in lines:
        # Hover can split a single caption into adjacent OCR fragments.
        # Keep the original boxes for geometry. Never join spaced words.
        words = query.split()
        if len(words) == 1 and len(line) > 1:
            if "".join(v for v, _ in line).casefold() != query.casefold():
                continue
            if any(
                not 0 <= b.x - a.x - a.width <= min(a.height, b.height) / 5
                or abs(a.y - b.y) > min(a.height, b.height) / 3
                for (_, a), (_, b) in zip(line, line[1:])
            ):
                continue
            words = [v for v, _ in line]
        if len(line) != len(words):
            continue
        label = visual.match([line], " ".join(words), origin, frame.size, scaled)
        if label and label.standalone:
            labels.append(visual.Label(query, label.rect, True))
    if len(labels) > 1:
        labels = [label for label in labels if read(frame, origin, label.rect)]
        if len(labels) != 1:
            raise ComputerError("Cannot distinguish the numeric fields.")
    return labels[0] if labels else None


def adjust(owner, hwnd, ident, target, guard):
    """Use unit clicks only, aborting on input or an unverified transition."""
    if not guard or ident.icon_pixels or not ident.visual_frame:
        raise ComputerError("A visible numeric field is required.")
    marker, check = guard
    window = owner._table.owner(hwnd)

    caption = None

    def sample(arrows):
        nonlocal caption
        check()
        if owner.win.foreground() != hwnd or window != (
            owner.win.pid(hwnd),
            owner.win.class_name(hwnd),
        ):
            raise ComputerError("The numeric control lost focus.")
        owner._require_visible(hwnd)
        owner._check_window(hwnd)
        frame, origin = visual.capture(hwnd)
        if (*origin, *frame.size) != ident.visual_frame:
            raise ComputerError("The numeric control moved.")
        # Re-reading the whole image after hover can split an unchanged
        # caption as other text repaints. Bind its exact pixels once. Every
        # later sample still reads the value and arrows from a fresh capture.
        l, t, r, b = ident.rect
        x, y = origin
        pixels = frame.crop((l - x - 2, t - y - 2, r - x + 2, b - y + 2)).tobytes()
        if caption is None:
            label = locate(frame, origin, ident.name)
            if not label or not label.standalone or label.rect != ident.rect:
                raise ComputerError("The numeric label changed.")
            caption = pixels
        elif pixels != caption:
            raise ComputerError("The numeric label changed.")
        result = read(frame, origin, ident.rect, arrows=arrows)
        check()
        return result

    current = sample(False)
    if not current or abs(current[0] - target) > 10:
        raise ComputerError("Need one integer field within ten steps.")
    value, (left, y, right) = current
    h = ident.rect[3] - ident.rect[1]
    direction = 1 if value < target else -1
    point = (right - h // 2 - 1 if direction > 0 else left + h // 2, y)
    arrived = owner._pointer.show(*point, marker, label="Adjust")
    if not arrived.wait(1.5):
        raise ComputerError("Could not preview the numeric control.")
    check()
    marker = owner.win.hover_button(hwnd, point, check)
    owner._pointer.acknowledge_hover(marker)

    def check_input():
        owner.input_guard.check_since(marker)

    check = check_input
    time.sleep(0.10)
    if sample(True) != current:
        raise ComputerError("Could not confirm both stepper arrows.")
    clicks = 0
    while value != target:
        check()
        marker = owner.win.click(
            *point, hwnd, on_sent=owner._pointer.pulse, visual_frame=ident.visual_frame
        )
        if type(marker) is not int:
            raise ComputerError("Numeric click not verified.")
        owner.input_guard.note_click(marker)
        clicks += 1
        value += direction
        expected = (value, current[1])
        if sample(True) != expected:
            raise ComputerError("The number did not change by one. Stopped.")
    if sample(True) != (target, current[1]):
        raise ComputerError("Numeric value did not settle.")
    return {
        "confirmed": True,
        "verified_number": str(target),
        "step_count": clicks,
        "detail": "Verified the requested integer twice.",
    }
