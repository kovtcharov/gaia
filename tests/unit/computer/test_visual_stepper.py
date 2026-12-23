# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Verify physical number steps, invalid observations and interruptions."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import ComputerError
from gaia.computer.providers.windows import stepper


def field(monkeypatch, value="3", arrows=True, duplicate=False):
    im = Image.new("RGB", (300, 180), "#333333")
    pen = ImageDraw.Draw(im)
    pen.rectangle((130, 71, 219, 88), fill="#555555")
    if arrows:
        for x, direction in [(135, 1), (214, -1)]:
            pen.line(
                [(x + 2 * direction, 77), (x, 80), (x + 2 * direction, 82)],
                fill="white",
            )

    def lines(tile):
        box = SimpleNamespace(x=175 - 59 - 3, y=tile.height // 2 - 4, width=6, height=8)
        return [[(value, box)] * (2 if duplicate else 1)], tile.size

    monkeypatch.setattr(stepper.visual, "_lines", lines)
    return im


@pytest.mark.parametrize(
    "gap,shift,valid", [(2, 1, True), (6, 1, False), (2, 7, False)]
)
def test_split_caption_requires_adjacent_fragments(monkeypatch, gap, shift, valid):
    frame = field(monkeypatch)
    row = [
        ("Si", SimpleNamespace(x=70, y=75, width=20, height=11)),
        ("zE", SimpleNamespace(x=90 + gap, y=75 + shift, width=28, height=10)),
    ]
    monkeypatch.setattr(stepper.visual, "_lines", lambda image: ([row], frame.size))
    label = stepper.locate(frame, (0, 0), "Size")
    assert bool(label) == valid
    if valid:
        assert label.text == "Size"
        assert label.rect == (70, 75, 120, 86)
    assert not stepper.locate(frame, (0, 0), "Site")


@pytest.mark.parametrize("value", ["-1", "1.0", "1 m", "3%", "3000", "O", "01"])
def test_rejects_inexact_integers(monkeypatch, value):
    im = field(monkeypatch, value)
    assert stepper.read(im, (0, 0), (70, 75, 120, 86)) is None


def test_arrow_pair_and_number_must_be_unique(monkeypatch):
    for options in (dict(arrows=False), dict(duplicate=True), {}):
        im = field(monkeypatch, **options)
        result = stepper.read(im, (-400, 20), (-330, 95, -280, 106), arrows=True)
        assert result == (None if options else (3, (-270, 100, -180)))


@pytest.mark.parametrize(
    "goal,values,clicks,ok",
    [
        (5, [3, 3, 4, 5, 5], 2, True),
        (2, [3, 3, 2, 2], 1, True),
        (4, [3, 3, 4, 4], 1, True),
        (6, [3, 3], 1, False),
        (3, [3, 3, 3], 0, True),
        (4, [3, 4], 0, False),
        (5, [3, 3, 5], 1, False),
        (5, [3, 3, 3], 1, False),
        (4, [3, 3, 4, 3], 1, False),
        (30, [3], 0, False),
        (4, [3, None], 0, False),
    ],
)
def test_checks_every_step(monkeypatch, goal, values, clicks, ok):
    owner = Mock()
    owner._table.owner.return_value = (7, "Window")
    owner.win.foreground.return_value = 1
    owner.win.pid.return_value = 7
    owner.win.class_name.return_value = "Window"
    owner.win.hover_button.return_value = 10
    owner.win.click.side_effect = [11, 12]
    ident = SimpleNamespace(
        name="Size",
        rect=(70, 75, 120, 86),
        standalone=True,
        icon_pixels=None,
        visual_frame=(0, 0, 300, 180),
    )
    monkeypatch.setattr(stepper.time, "sleep", Mock())
    monkeypatch.setattr(
        stepper.visual, "capture", lambda hwnd: (Image.new("RGB", (300, 180)), (0, 0))
    )
    monkeypatch.setattr(stepper, "locate", Mock(return_value=ident))
    if goal == 6:
        frame = Image.new("RGB", (300, 180))
        changed = frame.copy()
        changed.putpixel((80, 81), (255, 255, 255))
        monkeypatch.setattr(
            stepper.visual,
            "capture",
            Mock(side_effect=[(im, (0, 0)) for im in (frame, frame, changed)]),
        )
    samples = [None if v is None else (v, (130, 80, 220)) for v in values]
    monkeypatch.setattr(stepper, "read", Mock(side_effect=samples))
    args = (owner, 1, ident, goal, (1, Mock()))
    if ok:
        result = stepper.adjust(*args)
        assert result["verified_number"] == str(goal)
        assert result["step_count"] == clicks
    else:
        with pytest.raises(ComputerError):
            stepper.adjust(*args)
    stepper.locate.assert_called_once()
    assert owner.win.click.call_count == clicks
    if clicks:
        assert owner.win.click.call_args.args[:2] == ((214 if goal > 3 else 135), 80)


def test_matching_tooltip_does_not_hide_field_or_resolve_two_fields(monkeypatch):
    frame = field(monkeypatch)
    lines = [
        [("Size", SimpleNamespace(x=70, y=y, width=50, height=11))] for y in (75, 120)
    ]
    monkeypatch.setattr(stepper.visual, "_lines", lambda image: (lines, frame.size))
    monkeypatch.setattr(stepper, "read", lambda image, origin, rect: rect[1] == 75)
    assert stepper.locate(frame, (0, 0), "Size").rect == (70, 75, 120, 86)
    for valid in (True, False):
        monkeypatch.setattr(stepper, "read", Mock(return_value=valid))
        with pytest.raises(ComputerError):
            stepper.locate(frame, (0, 0), "Size")
