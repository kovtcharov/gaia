# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Move a single solid object using its visible silhouette, independent of UIA."""

import hashlib
import time

from gaia.computer.errors import NotConfirmed, Refused
from gaia.computer.providers.windows import gestures, visual

# PIL hue wraps at 256. Exclude neutral surfaces, shadows and pale highlights.
HUES = {
    "red": (246, 9),
    "orange": (10, 29),
    "yellow": (30, 51),
    "green": (52, 111),
    "cyan": (112, 139),
    "blue": (140, 188),
    "purple": (189, 217),
    "pink": (218, 245),
}
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


def mask(image, color):
    from PIL import ImageChops

    if color not in HUES:
        raise Refused("Specify one supported object color.")
    low, high = HUES[color]
    hue, sat, light = image.convert("HSV").split()
    colors = hue.point(
        lambda v: (
            255 if (low <= v <= high if low <= high else v >= low or v <= high) else 0
        )
    )
    vivid = ImageChops.darker(sat, light).point(lambda v: 255 if v >= 75 else 0)
    return ImageChops.darker(colors, vivid)


def objects(binary):
    """Find connected regions at low resolution and refine bounds at native size."""
    from PIL import Image

    w, h = binary.size
    small = binary.resize((max(1, w // 8), max(1, h // 8)), Image.Resampling.BOX)
    nx, ny = small.size
    pending = {(k % nx, k // nx) for k, v in enumerate(small.tobytes()) if v >= 100}
    while pending:
        component = [pending.pop()]
        for x, y in component:
            for point in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if point in pending:
                    pending.remove(point)
                    component.append(point)
        if len(component) < 48:
            continue
        xs, ys = zip(*component)
        l, t = max(0, (min(xs) - 1) * w // nx), max(0, (min(ys) - 1) * h // ny)
        r, b = min(w, (max(xs) + 2) * w // nx), min(h, (max(ys) + 2) * h // ny)
        # The padded crop can include a sliver of a neighboring object.
        # Only extend the bounds through contiguous occupied rows/columns
        # around the coarse component, never across a gap.
        cols, rows = binary.crop((l, t, r, b)).getprojection()
        a, d = occupied_span(cols)
        c, e = occupied_span(rows)
        if min(d - a, e - c) >= 64:
            yield l + a, t + c, l + d, t + e


def occupied_span(projection):
    middle = len(projection) // 2
    left = right = middle
    while left > 0 and projection[left - 1]:
        left -= 1
    while right < len(projection) and projection[right]:
        right += 1
    return left, right


def select(binary, boxes, shape, position):
    if not boxes:
        raise Refused("No matching canvas object.")
    matches = [box for box in boxes if shape_matches(binary.crop(box), shape)]
    if not matches:
        raise Refused("The object does not match the requested shape.")
    if position:
        axes = {
            "leftmost": (0, 1),
            "rightmost": (0, -1),
            "topmost": (1, 1),
            "bottommost": (1, -1),
        }
        if position not in axes:
            raise Refused("Use leftmost, rightmost, topmost or bottommost.")
        axis, sign = axes[position]
        # Require unambiguous separation, not a few pixels of misalignment.
        matches.sort(key=lambda b: sign * (b[axis] + b[axis + 2]))
        first = matches[0]
        for other in matches[1:]:
            a, b = (first, other) if sign == 1 else (other, first)
            # Both edges must agree on the order. This allows staggered rows
            # without treating a larger object or snap jitter as a clear lead.
            # Handle jitter is measured in physical pixels and does not
            # scale with the size of the artwork.
            if min(b[i] - a[i] for i in (axis, axis + 2)) < 8:
                raise Refused("Multiple matching canvas objects.")
        matches = [first]
    if len(matches) != 1:
        raise Refused("Multiple matching canvas objects.")
    box = matches[0]
    l, t, r, b = box
    x, y = (l + r) // 2, (t + b) // 2
    tile = binary.crop(box)
    if (
        tile.histogram()[255] < tile.width * tile.height * 0.55
        or binary.crop((x - 6, y - 6, x + 6, y + 6)).getextrema()[0] != 255
    ):
        raise Refused("The object's center is not solid enough to drag.")
    return box, tile


def target(frame, color):
    binary = mask(frame, color)
    return select(binary, list(objects(binary)), "object", "")


def interior_digest(frame, box):
    # A transfer of selection can repaint handles along the old outline.
    # Compare the exact same interior coordinates across both frames.
    l, t, r, b = box
    return hashlib.sha256(frame.crop((l + 6, t + 6, r - 6, b - 6)).tobytes()).digest()


def peers(frame, boxes, selected):
    """Bind all other large same-color components to their window-local pixels."""
    return tuple(
        (box, interior_digest(frame, box)) for box in sorted(boxes) if box != selected
    )


def shape_matches(tile, shape):
    from PIL import Image, ImageChops, ImageDraw

    if shape in ("object", "shape", "block", "tile", "card"):
        return True
    if shape in ("circle", "square") and abs(tile.width - tile.height) > 0.05 * max(
        tile.size
    ):
        return False
    outline = Image.new("L", tile.size)
    draw = ImageDraw.Draw(outline)
    if shape in ("ellipse", "oval", "circle"):
        draw.ellipse((0, 0, tile.width - 1, tile.height - 1), fill=255)
    elif shape in ("rectangle", "square"):
        draw.rectangle((0, 0, tile.width - 1, tile.height - 1), fill=255)
    else:
        return False
    return (
        ImageChops.difference(outline, tile).histogram()[255]
        < tile.width * tile.height * 0.04
    )


def identify(frame, origin, color, shape="object", position=""):
    from gaia.computer.providers.windows.controls import Identity

    binary = mask(frame, color)
    boxes = list(objects(binary))
    box, _ = select(binary, boxes, shape, position)
    qualifier = position + " " if position else ""
    x, y = origin
    l, t, r, b = box
    return Identity(
        name=f"Move {qualifier}{color} {shape}",
        object_position=position,
        object_peers=peers(frame, boxes, box),
        object_shape=shape,
        visual=True,
        canvas=True,
        object_color=color,
        object_digest=hashlib.sha256(frame.crop(box).tobytes()).digest(),
        visual_frame=(*origin, *frame.size),
        rect=(x + l, y + t, x + r, y + b),
    )


def locate(provider, info, color, shape="object", position=""):
    frame, origin, check = provider._capture_window(info)
    item = identify(frame, origin, color, shape, position)
    check()
    return item


def validate(item, live):
    if (
        item.in_visual_frame(live.visual_frame).rect != live.rect
        or item.object_digest != live.object_digest
        or item.object_peers != live.object_peers
    ):
        raise Refused("The object changed. Inspect the window again.")


def plan(image, box, direction):
    if direction not in DIRECTIONS:
        raise Refused("Choose left, right, up or down for a small object move.")
    l, t, r, b = box
    dx, dy = DIRECTIONS[direction]
    step = max(24, min(120, round((r - l if dx else b - t) * 0.25)))
    dx, dy = dx * step, dy * step
    # Require an unobstructed strip of background around the entire sweep.
    left, top, right, bottom = (
        min(l, l + dx) - 12,
        min(t, t + dy) - 12,
        max(r, r + dx) + 12,
        max(b, b + dy) + 12,
    )
    if left < 0 or top < 0 or right > image.width or bottom > image.height:
        raise Refused("The object would leave the visible surface.")
    strips = [
        (left, top, right, t - 4),
        (left, b + 4, right, bottom),
        (left, t - 4, l - 4, b + 4),
        (r + 4, t - 4, right, b + 4),
    ]
    bands = [image.crop(s).convert("RGB").getextrema() for s in strips]
    if any(
        max(hi for _, hi in channel) - min(lo for lo, _ in channel) > 18
        for channel in zip(*bands)
    ):
        raise Refused("The path is obstructed or the background is not uniform.")
    x, y = (l + r) // 2, (t + b) // 2
    return (x, y), (x + dx, y + dy)


def displacement(frame, color, box, tile, delta, stationary=()):
    from PIL import ImageChops

    try:
        binary = mask(frame, color)
        boxes = list(objects(binary))
        if len(boxes) != len(stationary) + 1:
            return None
        for prior, digest in stationary:
            nearby = [
                b for b in boxes if all(abs(x - y) <= 1 for x, y in zip(prior, b))
            ]
            if len(nearby) != 1 or interior_digest(frame, prior) != digest:
                return None
            boxes.remove(nearby[0])
        actual, changed = select(binary, boxes, "object", "")
    except Refused:
        return None
    # A directional nudge can snap to a nearby grid or alignment guide.
    # Permit up to a quarter step along the requested axis (at most 16 px)
    # while independently checking for resize, lateral motion and shape change.
    if any(abs(a - b) > 3 for a, b in zip(tile.size, changed.size)):
        return None
    shift = tuple(
        round((actual[i] + actual[i + 2] - box[i] - box[i + 2]) / 2) for i in (0, 1)
    )
    if any(abs(a - b) > min(16, max(3, abs(b) * 0.25)) for a, b in zip(shift, delta)):
        return None
    diff = ImageChops.difference(tile, changed.resize(tile.size))
    if (
        diff.point(lambda v: 255 if v > 80 else 0).histogram()[255]
        > tile.width * tile.height * 0.025
    ):
        return None
    return shift


def move(provider, hwnd, item, direction):
    win, guard = provider.win, provider.input_guard
    if not guard or not win.ensure_dpi_aware():
        raise Refused("Moving an object requires an interactive DPI-aware desktop.")
    check = guard.begin()
    if not provider.focus_window(hwnd, check):
        raise Refused("Bring the drawing window to the front.")
    info = provider._window_info(hwnd)
    window = win.window_frame(hwnd)
    image, origin, owner = provider._capture_window(info)
    color = item.object_color
    live = identify(image, origin, color, item.object_shape, item.object_position)
    validate(item, live)
    box = tuple(a - b for a, b in zip(live.rect, origin * 2))
    tile = mask(image.crop(box), color)
    start, end = plan(image, box, direction)
    delta = tuple(b - a for a, b in zip(start, end))

    def surface():
        if win.window_frame(hwnd) != window or win.pid(hwnd) != info.pid:
            raise Refused(
                "The drawing window changed. Check the result before continuing."
            )
        return (*origin, origin[0] + image.width, origin[1] + image.height)

    owner()
    check()
    gestures.drag(win, hwnd, surface, start, end, guard, check=check)
    observed = None
    for delay in (0.14, 0.20):
        time.sleep(delay)
        surface()
        owner()
        current, pos = visual.capture(hwnd)
        owner()
        shift = displacement(current, color, box, tile, delta, item.object_peers)
        if (
            pos != origin
            or current.size != image.size
            or win.foreground() != hwnd
            or shift is None
            or (observed is not None and observed != shift)
        ):
            raise NotConfirmed(
                "canvas object", "drag", item.name, "no stable matching displacement"
            )
        observed = shift
    return {
        "confirmed": True,
        "direction": direction,
        "displacement_pixels": max(map(abs, observed)),
        "detail": "Verified the object's new position in two window images. Do not repeat the drag.",
    }
