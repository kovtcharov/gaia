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


def _solid(pixels, x, y, radius):
    """Ignore edge antialiasing but require a uniform interior on both axes."""
    rgb = pixels[x, y]
    for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
        if any(abs(a - b) > 5 for a, b in zip(pixels[x + dx, y + dy], rgb)):
            return False
    return True


def _outlined(pixels, x, y, pitch):
    # At fractional scale the ring straddles pixels. Look for its strongest
    # chromatic sample on each axis, with a consistent hue on all four sides.
    angles = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        samples = (
            pixels[x + dx * r, y + dy * r]
            for r in range(round(pitch * 0.54), round(pitch * 0.77) + 1)
        )
        rgb = max(samples, key=lambda p: max(p) - min(p))
        if max(rgb) - min(rgb) < 60:
            return False
        angles.append(rgb_to_hsv(*rgb)[0])
    return all(abs((a - angles[0] + 0.5) % 1 - 0.5) <= 0.055 for a in angles)


def _palettes(image):
    import re

    # Scan only dark runs in the toolbar. Compute spacing from the adjacent
    # grey centre, then sample the row directly in native window coordinates.
    pixels = image.load()
    mask = image.convert("L").point([int(i <= 18) for i in range(256)]).tobytes()
    dark = re.compile(rb"\x01{6,60}")
    seen = set()
    for y in range(4, image.height - 4, 4):
        start = y * image.width
        for run in dark.finditer(mask, start, start + image.width):
            x = (run.start() + run.end()) // 2 - start
            size = run.end() - run.start()
            if x < 30 or x + 30 >= image.width or _name(pixels[x, y]) != "black":
                continue
            top = bottom = y
            while top > 0 and y - top < 60 and mask[(top - 1) * image.width + x]:
                top -= 1
            while (
                bottom + 1 < image.height
                and bottom - y < 60
                and mask[(bottom + 1) * image.width + x]
            ):
                bottom += 1
            cy = (top + bottom + 1) // 2
            diameter = bottom - top + 1
            if (x, cy) in seen or not 6 <= diameter <= 60 or abs(size - diameter) > 3:
                continue
            # A scan near the edge can shift the midpoint by one pixel.
            # Re-centre on the widest chord before multiplying by the pitch.
            anchor = cy * image.width + x
            if not mask[anchor]:
                continue
            first = mask.rfind(b"\x00", anchor - diameter, anchor) + 1
            last = mask.find(b"\x00", anchor, anchor + diameter + 1)
            if first == 0 or last < 0 or abs(last - first - diameter) > 3:
                continue
            x = (first + last + 1) // 2 - cy * image.width
            if (x, cy) in seen:
                continue
            seen.add((x, cy))

            def grey(i):
                rgb = pixels[i, cy]
                return 85 <= min(rgb) and max(rgb) <= 190 and max(rgb) - min(rgb) <= 6

            limit = min(image.width, x + 3 * diameter + 1)
            left = next((i for i in range(x + diameter, limit) if grey(i)), None)
            if left is None:
                continue
            right = left + 1
            while right < limit and grey(right):
                right += 1
            pitch = (right + left + 1) // 2 - x
            if not 14 <= pitch <= 80 or not 0.36 * pitch <= diameter <= 0.75 * pitch:
                continue
            if x < 2.5 * pitch or cy < pitch or cy + 1.3 * pitch >= image.height:
                continue
            if _name(pixels[x, cy + pitch]) != "white":
                continue
            # The first column gives an independent spacing measurement.
            # Use it to disambiguate rounded horizontal centres at odd scales.
            lo = hi = cy + pitch
            while lo > cy and _name(pixels[x, lo - 1]) == "white":
                lo -= 1
            while (
                hi + 1 < image.height
                and hi - lo < pitch
                and _name(pixels[x, hi + 1]) == "white"
            ):
                hi += 1
            vertical = (lo + hi + 1) // 2 - cy
            if abs(vertical - pitch) > 1 or abs(hi - lo + 1 - diameter) > 4:
                continue
            pitch = vertical
            if x < 2.5 * pitch or cy + 1.3 * pitch >= image.height:
                continue
            wx, wy = x - round(1.5 * pitch), cy + round(pitch / 5)
            if not _solid(pixels, wx, wy, pitch // 4) or not _outlined(
                pixels, wx, wy, pitch
            ):
                continue
            row = []
            for cx in range(x, image.width - pitch // 2, pitch):
                if not _solid(pixels, cx, cy, max(2, pitch // 8)):
                    break
                rgb = pixels[cx, cy]
                if rgb == pixels[cx + pitch // 2, cy]:
                    break
                row.append((cx, rgb))
            if len(row) >= 7 and len(set(rgb for _, rgb in row)) >= 7:
                yield row, cy, pitch, (wx, wy, pixels[wx, wy])


def fingerprint(evidence):
    """Bind the well's position and the target RGB, independent of its old fill."""
    import struct

    x, y, rgb = evidence
    return struct.pack(">II3B", x, y, *rgb)


def locate(image, origin, query):
    """Return the window-relative evidence and screen rect of one choice."""
    if not query.endswith(" swatch") or min(image.size) < 64:
        return None
    name = query.removesuffix(" swatch")
    strip = image.crop((0, 0, image.width, min(image.height // 2, 360))).convert("RGB")
    matches = []
    for index, (row, y, pitch, (wx, wy, current)) in enumerate(_palettes(strip)):
        if index:
            return None
        for x, rgb in row:
            if name == "white":
                if x != row[0][0]:
                    continue
                rgb = strip.getpixel((x, y + pitch))
            if _name(rgb) != name:
                continue
            cy = y + pitch if name == "white" else y
            radius = max(2, pitch // 6)
            if not _solid(strip.load(), x, cy, max(2, pitch // 8)):
                continue
            sx, sy = x + origin[0], cy + origin[1]
            rect = (sx - radius, sy - radius, sx + radius, sy + radius)
            matches.append((rect, (wx, wy, rgb), current == rgb))
    return matches[0] if len(matches) == 1 else None
