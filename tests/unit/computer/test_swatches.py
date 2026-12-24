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


@pytest.mark.parametrize("scale", [0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
def test_resampled_palette_preserves_hit_point_and_active_color(scale):
    image = palette()
    scaled = image.resize(tuple(round(i * scale) for i in image.size))
    for name, x, y in [("red", 212, 72), ("blue", 308, 72), ("white", 140, 96)]:
        rect, _, active = swatches.locate(scaled, (-530, 20), name + " swatch")
        assert abs((rect[0] + rect[2]) / 2 + 530 - x * scale) <= 1
        assert abs((rect[1] + rect[3]) / 2 - 20 - y * scale) <= 1
        assert active == (name == "red")


def test_rejects_two_palettes_or_partial_focus_indicator():
    double = Image.new("RGB", (1600, 480))
    double.paste(palette(), (0, 0))
    double.paste(palette(), (800, 0))
    assert swatches.locate(double, (0, 0), "blue swatch") is None
    clipped = palette()
    ImageDraw.Draw(clipped).rectangle((100, 59, 108, 63), fill=(35, 38, 45))
    assert swatches.locate(clipped, (0, 0), "blue swatch") is None


@pytest.mark.parametrize("rgb", [(136, 0, 21), (240, 152, 163), (183, 59, 90)])
def test_dark_red_pink_and_rose_do_not_match_red(rgb):
    image = palette()
    ImageDraw.Draw(image).ellipse((206, 66, 217, 77), fill=rgb)
    assert swatches.locate(image, (0, 0), "red swatch") is None


@pytest.mark.parametrize(
    "case", ["owned", "foreign", "large", "active", "unowned", "other"]
)
def test_tooltip_detection_is_limited_to_small_owned_popups(case):
    win = Mock()
    win.root.return_value = 11
    win.foreground.return_value = 7
    win.owner.return_value = 8 if case == "unowned" else 7
    win.pid.side_effect = lambda hwnd: hwnd if case == "foreign" else 42
    win.user32.GetWindowLongW.return_value = 0 if case == "active" else 0x08000000
    win.window_frame.return_value = (0, 0, 60, 150 if case == "large" else 40)
    win.class_name.return_value = "dialog" if case == "other" else controls.WINUI_POPUP
    assert controls._Win32.tooltip_over(win, 7, (10, 20)) == (case == "owned")


@pytest.mark.parametrize("case", ["cleared", "stuck", "moved", "focus", "user"])
def test_tooltip_clear_requires_original_target_and_no_interrupt(monkeypatch, case):
    from gaia.computer.errors import Refused, UserInterrupted

    monkeypatch.setattr(controls.time, "sleep", lambda delay: None)
    provider = Mock()
    win = provider.win
    win.hover_button.return_value = 12
    win.foreground.return_value = 9 if case == "focus" else 7
    win.root.return_value = 11 if case == "stuck" else 7
    point = (10, 20)
    aim = Mock(return_value=(11, 20) if case == "moved" else point)
    check = Mock()
    if case == "user":
        provider.input_guard.check_since.side_effect = UserInterrupted("interrupted")
    if case == "cleared":
        controls._clear_hover_tip(provider, 7, point, aim, check)
        aim.assert_called_once()
        assert provider.input_guard.check_since.call_count == 2
    else:
        with pytest.raises(UserInterrupted if case == "user" else Refused):
            controls._clear_hover_tip(provider, 7, point, aim, check)
    win.hover_button.assert_called_once_with(7, point, check)
    win.click.assert_not_called()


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
