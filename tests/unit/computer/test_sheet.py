# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Image-only page localization and gesture evidence."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import NotConfirmed, Refused
from gaia.computer.providers.windows import paint, sheet
from gaia.computer.providers.windows.controls import BUTTON, Identity


def page():
    image = Image.new("RGB", (640, 400), "#212121")
    image.paste("white", (50, 50, 310, 350))
    return image


def test_single_page():
    image = page()
    assert sheet.sheet(image) == (50, 50, 310, 350)
    image.paste("white", (360, 50, 620, 350))
    with pytest.raises(Refused):
        sheet.sheet(image)


@pytest.mark.parametrize(
    "box", [(50, 0, 310, 350), (50, 50, 310, 400), (0, 50, 310, 350)]
)
def test_clipped_page(box):
    image = page()
    image.paste("white", box)
    with pytest.raises(Refused):
        sheet.sheet(image)


def test_solid_object_is_not_blank_paper():
    image = page()
    image.paste("green", (70, 70, 290, 330))
    with pytest.raises(Refused):
        sheet.sheet(image)


def test_existing_content():
    image = page()
    image.putpixel((89, 128), (0, 0, 0))
    with pytest.raises(Refused):
        sheet.sheet(image)


@pytest.mark.parametrize("shape", ["Oval", "Rectangle", "Line"])
def test_distinguishes_shapes(shape):
    image = Image.new("RGB", (310, 300), "white")
    after = image.copy()
    a, b = (50, 45), (255, 260)
    draw = ImageDraw.Draw(after)
    {"Rectangle": draw.rectangle, "Oval": draw.ellipse, "Line": draw.line}[shape](
        [a, b], fill="green"
    )
    for candidate in ("Rectangle", "Oval", "Line"):
        assert sheet.verified(image, after, a, b, candidate) == (shape == candidate)
    assert not sheet.verified(image, image, a, b, shape)
    after.putpixel((12, 17), (0, 0, 0))
    assert not sheet.verified(image, after, a, b, shape)


def test_horizontal_line():
    box = (0, 0, 300, 300)
    assert paint.endpoints("20,50 80,50", box, line=True) == [(60, 150), (240, 150)]
    with pytest.raises(Refused):
        paint.endpoints("20,50 80,50", box)
    with pytest.raises(Refused):
        paint.endpoints("20,50 21,50", box, line=True)


def test_tool_mismatch():
    ui = Mock()
    ui.walk.return_value = [
        (Identity(name="Rectangle", control_type=BUTTON), {"offscreen": False}, None)
    ]
    provider = Mock()
    provider._outlined_tools.return_value = [("Rectangle", (1, 2, 3, 4))]
    with pytest.raises(Refused, match="toolbar"):
        sheet.check_tool(provider, 1, page(), (0, 0), "Oval", ui=ui)
    sheet.check_tool(provider, 1, page(), (0, 0), "Rectangle", ui=ui)


@pytest.mark.parametrize("case", ["ok", "transient", "layout", "owner"])
def test_drag(monkeypatch, case):
    p = Mock()
    p._window_info.return_value = NS(pid=7)
    p.win.pid.return_value = 8 if case == "owner" else 7
    p.win.foreground.return_value = 1
    image = page()
    p._capture_window.return_value = image, (10, 20), Mock()
    ident = Identity(
        name="canvas",
        rect=(50, 50, 310, 350),
        visual_frame=(0, 0, 640, 400),
        sheet_shape="Rectangle",
    )
    if case == "layout":
        ident = ident.translated(0, 2)
    changed = image.copy()
    ImageDraw.Draw(changed).rectangle((115, 125, 245, 275), fill="green")
    drag = Mock()
    monkeypatch.setattr(sheet.gestures, "drag", drag)
    monkeypatch.setattr(sheet.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        sheet.visual,
        "capture",
        Mock(
            side_effect=[
                (changed, (10, 20)),
                (image if case == "transient" else changed, (10, 20)),
            ]
        ),
    )

    def run():
        return sheet.draw(p, 1, ident, "25,25 75,75")

    if case == "ok":
        assert run()["confirmed"]
    else:
        with pytest.raises(NotConfirmed if case == "transient" else Refused):
            run()
    assert drag.call_count == int(case in ("ok", "transient"))
