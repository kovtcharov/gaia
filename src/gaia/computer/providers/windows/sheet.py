# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Find a bounded blank sheet in a window and verify a single drawing gesture."""

import re
import time

from gaia.computer.errors import NotConfirmed, Refused
from gaia.computer.providers.windows import gestures, paint, visual

SHAPES = {"rectangle": "Rectangle", "oval": "Oval", "ellipse": "Oval", "line": "Line"}


def sheet(frame):
    """Intersect flat runs, then check the entire interior and its four edges."""
    gray = frame.convert("L")
    width, height = gray.size
    runs = re.compile(rb"(.)\1{159,}", re.S)
    candidates = set()
    seen = set()
    for y in range(height // 24, height, max(1, height // 12)):
        for row in runs.finditer(gray.crop((0, y, width, y + 1)).tobytes()):
            left, right = row.span()
            if left < 1 or right >= width:
                continue
            x = (left + right) // 2
            for col in runs.finditer(gray.crop((x, 0, x + 1, height)).tobytes()):
                top, bottom = col.span()
                if not top <= y < bottom or top < 1 or bottom >= height:
                    continue
                box = (left, top, right, bottom)
                if (
                    box in seen
                    or (right - left) * (bottom - top) < width * height * 0.10
                ):
                    continue
                seen.add(box)
                # A large solid object can itself look like an empty page.
                # Limit this gesture to light, neutral paper.
                bands = frame.crop(box).convert("RGB").getextrema()
                low = min(lo for lo, _ in bands)
                if low < 225 or max(hi for _, hi in bands) - low > 3:
                    continue
                # A flat wall or sidebar has no enclosed paper edge.
                color = gray.getpixel((x, y))
                if all(
                    abs(gray.getpixel(point) - color) >= 12
                    for i in range(1, 10)
                    for xx, yy in [
                        (
                            left + (right - left) * i // 10,
                            top + (bottom - top) * i // 10,
                        )
                    ]
                    for point in (
                        (left - 1, yy),
                        (right, yy),
                        (xx, top - 1),
                        (xx, bottom),
                    )
                ):
                    candidates.add(box)
    if len(candidates) != 1:
        raise Refused(
            "Show one fully visible blank white drawing page with distinct edges."
        )
    return candidates.pop()


def check_tool(provider, hwnd, frame, origin, shape, *, ui=None):
    """Use exposed drawing buttons to catch an inactive or conflicting tool."""
    from gaia.computer.providers.windows.controls import BUTTON

    def inspect(ui):
        buttons = [
            row
            for row in ui.walk(hwnd, listing=True)
            if row[0].control_type == BUTTON
            and row[1].get("offscreen") is False
            and SHAPES.get(row[0].name.casefold())
        ]
        if buttons:
            active = provider._outlined_tools(frame, origin, buttons)
            if len(active) != 1 or SHAPES.get(active[0][0].casefold()) != shape:
                raise Refused(
                    f"Click the {shape} toolbar button first, then inspect the canvas again."
                )

    if ui is None:
        provider._com(inspect)
    else:
        inspect(ui)


def locate(provider, info, shape, *, ui=None):
    from gaia.computer.providers.windows.controls import Identity

    frame, origin, check = provider._capture_window(info)
    left, top, right, bottom = sheet(frame)
    check_tool(provider, info.hwnd, frame, origin, shape, ui=ui)
    check()
    x, y = origin
    return Identity(
        name=f"Blank canvas for {shape}",
        canvas=True,
        visual=True,
        rect=(left + x, top + y, right + x, bottom + y),
        visual_frame=(*origin, *frame.size),
        sheet_shape=shape,
    )


def verified(before, after, start, end, shape):
    from PIL import Image, ImageChops, ImageDraw

    if before.size != after.size:
        return False
    if shape == "Rectangle":
        return paint.verified(before, after, start, end, False)
    diff = ImageChops.difference(before.convert("RGB"), after.convert("RGB")).convert(
        "L"
    )
    mask = diff.point(lambda v: 255 if v >= 24 else 0)
    if shape == "Oval":
        if not paint.verified(before, after, start, end, True):
            return False
        # A filled rectangle also covers the entire ellipse perimeter.
        return all(
            not mask.getpixel(
                (
                    round(start[0] + u * (end[0] - start[0])),
                    round(start[1] + v * (end[1] - start[1])),
                )
            )
            for u in (0.09, 0.91)
            for v in (0.09, 0.91)
        )
    if shape != "Line":
        return False
    allowed = Image.new("L", mask.size)
    draw = ImageDraw.Draw(allowed)
    draw.line([start, end], fill=255, width=21)
    for x, y in (start, end):
        draw.rectangle((x - 10, y - 10, x + 10, y + 10), fill=255)
    if ImageChops.subtract(mask, allowed).getbbox():
        return False
    for i in range(1, 20):
        x, y = (round(a + (b - a) * i / 20) for a, b in zip(start, end))
        if not mask.crop((x - 3, y - 3, x + 4, y + 4)).getbbox():
            return False
    return True


def draw(provider, hwnd, ident, value):
    win, guard = provider.win, provider.input_guard
    if not guard or not win.ensure_dpi_aware():
        raise Refused("Drawing needs an interactive DPI-aware desktop.")
    check = guard.begin()
    if not provider.focus_window(hwnd, check):
        raise Refused("Bring the drawing window to the front.")
    info = provider._window_info(hwnd)
    frame = win.window_frame(hwnd)
    image, origin, owner = provider._capture_window(info)
    check_tool(provider, hwnd, image, origin, ident.sheet_shape)
    box = sheet(image)
    x, y = origin
    l, t, r, b = box
    bounds = (l + x, t + y, r + x, b + y)
    if ident.in_visual_frame((*origin, *image.size)).rect != bounds:
        raise Refused("Canvas layout changed. Inspect the window again.")
    before = image.crop(box)
    start, end = paint.endpoints(value, bounds, line=ident.sheet_shape == "Line")

    def surface():
        if win.window_frame(hwnd) != frame or win.pid(hwnd) != info.pid:
            raise Refused("Drawing window changed. Check the result before continuing.")
        return bounds

    owner()
    surface()
    check()
    gestures.drag(win, hwnd, surface, start, end, guard, check=check)
    for delay in (0.12, 0.2):
        time.sleep(delay)
        surface()
        owner()
        current, pos = visual.capture(hwnd)
        owner()
        if (
            pos != origin
            or current.size != image.size
            or win.foreground() != hwnd
            or not verified(before, current.crop(box), start, end, ident.sheet_shape)
        ):
            raise NotConfirmed(
                "drawing canvas", "drag", ident.sheet_shape, "no stable matching shape"
            )
    return {
        "confirmed": True,
        "shape": ident.sheet_shape,
        "detail": "Verified the new shape in the window image. Do not repeat the drag.",
    }
