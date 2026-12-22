# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise visual swatches without loading a model or accessing the desktop."""

from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.providers.windows import controls, swatches

RED = (238, 33, 42)
BLUE = (46, 65, 210)


def palette(pitch=24, *, ring=True, duplicate=False, fill=RED):
    image = Image.new("RGB", (800, 480), (35, 38, 45))
    draw = ImageDraw.Draw(image)
    row = ["black", "gray", "maroon", RED, "orange", "yellow", "lime", BLUE]
    if duplicate:
        row[4] = RED
    for i, rgb in enumerate(row):
        x, y = 140 + i * pitch, 72
        r = pitch // 4
        draw.ellipse((x - r, y - r, x + r - 1, y + r - 1), fill=rgb)
        if not i:
            draw.ellipse(
                (x - r, y + pitch - r, x + r - 1, y + pitch + r - 1), fill="white"
            )
    x, y = 140 - 3 * pitch // 2, 72 + round(pitch / 5)
    for r, rgb in [
        (round(0.65 * pitch), "cyan" if ring else None),
        (round(0.42 * pitch), fill),
    ]:
        draw.ellipse(
            (x - r, y - r, x + r - 1, y + r - 1),
            fill=rgb if rgb == fill else None,
            outline=rgb,
        )
    return image


@pytest.mark.parametrize("pitch", [20, 24, 32, 40])
def test_swatch_rebinds_to_window_and_checks_active_well(pitch):
    origin = (-582, 23)
    image = palette(pitch)
    rect, key, selected = swatches.locate(image, origin, "blue swatch")
    assert not selected
    assert (rect[0] + rect[2]) // 2 == origin[0] + 140 + 7 * pitch
    assert (rect[1] + rect[3]) // 2 == origin[1] + 72
    assert swatches.locate(image, origin, "red swatch")[2]
    assert swatches.locate(palette(pitch, fill=BLUE), origin, "blue swatch") == (
        rect,
        key,
        True,
    )


def test_swatch_refuses_ambiguous_inactive_missing_or_canvas_pixels():
    for image in [
        palette(duplicate=True),
        palette(ring=False),
        Image.new("RGB", (800, 480), RED),
    ]:
        assert swatches.locate(image, (0, 0), "red swatch") is None
    assert swatches.locate(palette(), (0, 0), "pink swatch") is None


def test_only_requested_swatch_can_offer_an_action():
    provider = Mock(toolbar_request=None)
    provider.win.foreground.return_value = 7
    provider._capture_window.return_value = (palette(), (0, 0), Mock())
    info = Mock(hwnd=7, class_name="AnyEditor")
    match = controls.ControlProvider._visual_match
    assert match(provider, info, "red swatch", icon=True) is None
    provider.toolbar_request = "red swatch"
    active = match(provider, info, "red swatch", icon=True)
    assert active.visual_selected and not active.actions
    provider.toolbar_request = "blue swatch"
    target = match(provider, info, "blue swatch", icon=True)
    assert target.actions and not target.visual_selected
    provider.win.click.assert_not_called()
