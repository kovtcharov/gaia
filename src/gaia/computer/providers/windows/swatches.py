# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Resolve a colour in a visible two-row toolbar with a primary colour well."""

from colorsys import rgb_to_hsv


def _name(rgb):
    h, s, v = rgb_to_hsv(*rgb)
    if v <= 20:
        return "black"
    if s <= 0.05 and v >= 246:
        return "white"
    if s < 0.55 or v < 150:
        return None
    angle = 360 * h
    if angle < 10 or angle >= 350:
        return "red"
    for low, high, name in (
        (18, 34, "orange"),
        (48, 66, "yellow"),
        (105, 152, "green"),
        (215, 249, "blue"),
        (265, 305, "purple"),
    ):
        if low <= angle <= high:
            return name
    return None


def _runs(pixels, width, y):
    start = 0
    colour = pixels[0, y]
    for x in range(1, width):
        value = pixels[x, y]
        if value == colour:
            continue
        if 7 <= x - start <= 60:
            yield ((start + x) // 2, x - start, colour)
        start, colour = x, value


def _palettes(image):
    # Find regularly spaced solid swatches. Require neutral endpoints on
    # the left and an outlined primary sample larger than a swatch.
    pixels = image.load()
    seen = set()
    for y in range(4, image.height - 4, 4):
        runs = list(_runs(pixels, image.width, y))
        for i, (x, size, colour) in enumerate(runs):
            if i == 0 or _name(colour) != "black" or i + 6 >= len(runs):
                continue
            pitch = next(
                (
                    cx - x
                    for cx, _, rgb in runs[i + 1 : i + 4]
                    if 85 <= min(rgb) and max(rgb) <= 190 and max(rgb) - min(rgb) <= 5
                ),
                0,
            )
            if not 14 <= pitch <= 80 or not 0.4 * pitch <= size <= 0.85 * pitch:
                continue
            top = bottom = y
            while top > 0 and pixels[x, top - 1] == colour:
                top -= 1
            while bottom + 1 < image.height and pixels[x, bottom + 1] == colour:
                bottom += 1
            cy = (top + bottom + 1) // 2
            if (x, cy) in seen or not size <= bottom - top + 4 <= pitch:
                continue
            seen.add((x, cy))
            if cy + pitch >= image.height or _name(pixels[x, cy + pitch]) != "white":
                continue
            line = list(_runs(pixels, image.width, cy))
            row = []
            for cx, width, rgb in line:
                if cx < x + len(row) * pitch - 2:
                    continue
                if (
                    abs(cx - x - len(row) * pitch) > 2
                    or not 0.4 * pitch <= width <= 0.85 * pitch
                ):
                    break
                row.append((cx, rgb))
            if len(row) < 7 or len(set(rgb for _, rgb in row)) < 7:
                continue
            # Only accept a primary well whose separate focus ring is
            # visible on both sides. A secondary colour can be active.
            wy = cy + round(pitch / 5)
            wells = []
            for wx, width, rgb in _runs(pixels, image.width, wy):
                if not (
                    pitch < x - wx < 2 * pitch and 0.7 * pitch <= width <= 1.2 * pitch
                ):
                    continue
                for radius in range(round(pitch * 0.55), round(pitch * 0.8) + 1):
                    if wx - radius < 0:
                        break
                    left = pixels[wx - radius, wy]
                    right = pixels[wx + radius - 1, wy]
                    if left == right and left != rgb and max(left) - min(left) >= 65:
                        wells.append((wx, wy, rgb))
                        break
            if len(wells) == 1:
                yield row, cy, pitch, wells[0]


def fingerprint(evidence):
    """Bind the well's position and the target RGB, independent of its old fill."""
    import struct

    x, y, rgb = evidence
    return struct.pack(">II3B", x, y, *rgb)


def locate(image, origin, query):
    """Return the window-relative evidence and screen rect of one choice."""
    if not query.endswith(" swatch"):
        return None
    name = query.removesuffix(" swatch")
    strip = image.crop((0, 0, image.width, min(image.height // 2, 360))).convert("RGB")
    matches = []
    for row, y, pitch, (wx, wy, current) in _palettes(strip):
        for x, rgb in row:
            if name == "white":
                if x != row[0][0]:
                    continue
                rgb = strip.getpixel((x, y + pitch))
            if _name(rgb) != name:
                continue
            cy = y + pitch if name == "white" else y
            radius = max(2, pitch // 6)
            if any(
                strip.getpixel((x + dx, cy + dy)) != rgb
                for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius))
            ):
                continue
            sx, sy = x + origin[0], cy + origin[1]
            rect = (sx - radius, sy - radius, sx + radius, sy + radius)
            matches.append((rect, (wx, wy, rgb), current == rgb))
    return matches[0] if len(matches) == 1 else None
