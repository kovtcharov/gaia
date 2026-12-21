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
        box = binary.crop((l, t, r, b)).getbbox()
        if box:
            a, c, d, e = box
            if min(d - a, e - c) >= 64:
                yield l + a, t + c, l + d, t + e


def target(frame, color):
    binary = mask(frame, color)
    boxes = list(objects(binary))
    if len(boxes) != 1:
        raise Refused(
            "Multiple matching canvas objects."
            if boxes
            else "No matching canvas object."
        )
    box = boxes[0]
    l, t, r, b = box
    x, y = (l + r) // 2, (t + b) // 2
    tile = binary.crop(box)
    if (
        tile.histogram()[255] < tile.width * tile.height * 0.55
        or binary.crop((x - 6, y - 6, x + 6, y + 6)).getextrema()[0] != 255
    ):
        raise Refused("The object's center is not solid enough to drag.")
    return box, tile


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


def identify(frame, origin, color, shape="object"):
    from gaia.computer.providers.windows.controls import Identity

    box, tile = target(frame, color)
    if not shape_matches(tile, shape):
        raise Refused("The object does not match the requested shape.")
    x, y = origin
    l, t, r, b = box
    return Identity(
        name=f"Move {color} {shape}",
        object_shape=shape,
        visual=True,
        canvas=True,
        object_color=color,
        object_digest=hashlib.sha256(frame.crop(box).tobytes()).digest(),
        visual_frame=(*origin, *frame.size),
        rect=(x + l, y + t, x + r, y + b),
    )


def locate(provider, info, color, shape="object"):
    frame, origin, check = provider._capture_window(info)
    item = identify(frame, origin, color, shape)
    check()
    return item


def validate(item, live):
    if (
        item.in_visual_frame(live.visual_frame).rect != live.rect
        or item.object_digest != live.object_digest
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


def displacement(frame, color, box, tile, delta):
    from PIL import ImageChops

    try:
        actual, changed = target(frame, color)
    except Refused:
        return None
    # Editors can snap to a grid. Permit a small offset along the drag axis
    # while independently checking for resize, lateral motion and shape change.
    if any(abs(a - b) > 3 for a, b in zip(tile.size, changed.size)):
        return None
    shift = tuple(
        round((actual[i] + actual[i + 2] - box[i] - box[i + 2]) / 2) for i in (0, 1)
    )
    if any(abs(a - b) > min(10, max(3, abs(b) * 0.12)) for a, b in zip(shift, delta)):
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
    live = identify(image, origin, color, item.object_shape)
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
        shift = displacement(current, color, box, tile, delta)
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
