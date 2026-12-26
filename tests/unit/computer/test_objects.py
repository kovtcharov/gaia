# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Pointer moves based only on the visible object, not accessible controls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import NotConfirmed, Refused
from gaia.computer.providers.windows import objects as o


def scene(x=180, y=140, color="green", shape="ellipse"):
    frame = Image.new("RGB", (720, 470), "#eee")
    getattr(ImageDraw.Draw(frame), shape)((x, y, x + 239, y + 159), fill=color)
    return frame


@pytest.mark.parametrize("color", list(o.HUES))
def test_detect(color):
    rgb = {"purple": "#a040ff", "pink": "#ff40b0"}.get(color, color)
    assert o.target(scene(color=rgb), color)[0] == (180, 140, 420, 300)


@pytest.mark.parametrize(
    "direction,delta",
    [("right", (60, 0)), ("left", (-60, 0)), ("up", (0, -40)), ("down", (0, 40))],
)
def test_direction(direction, delta):
    frame = scene()
    box, tile = o.target(frame, "green")
    start, end = o.plan(frame, box, direction)
    assert start == (300, 220)
    assert end == (300 + delta[0], 220 + delta[1])
    assert (
        o.displacement(scene(180 + delta[0], 140 + delta[1]), "green", box, tile, delta)
        == delta
    )


@pytest.mark.parametrize(
    "case", ["duplicate", "blocked", "clipped", "hollow", "stale", "resize"]
)
def test_reject(case):
    frame = scene()
    item = o.identify(frame, (30, 40), "green")
    live = o.identify(frame, (-630, 60), "green")
    o.validate(item, live)
    draw = ImageDraw.Draw(frame)
    with pytest.raises(Refused):
        if case == "duplicate":
            draw.rectangle((500, 300, 600, 400), fill="green")
            o.target(frame, "green")
        elif case == "blocked":
            draw.rectangle((440, 230, 462, 250), fill="blue")
            o.plan(frame, o.target(frame, "green")[0], "right")
        elif case == "clipped":
            frame = scene(10)
            o.plan(frame, o.target(frame, "green")[0], "left")
        elif case == "hollow":
            draw.rectangle((280, 200, 320, 240), fill="white")
            o.target(frame, "green")
        elif case == "stale":
            o.validate(item, o.identify(scene(shape="rectangle"), (30, 40), "green"))
        else:
            o.validate(item, o.identify(scene(195), (30, 40), "green"))


@pytest.mark.parametrize(
    "case",
    ["snap", "copy", "drift", "wrong", "transient", "nochange", "resize", "replaced"],
)
def test_verify_motion(monkeypatch, case):
    p = Mock()
    p._window_info.return_value = SimpleNamespace(pid=9)
    p.win.pid.return_value = 9
    p.win.foreground.return_value = 1
    image = scene()
    origin = (-800, 20)
    p._capture_window.return_value = image, origin, Mock()
    item = o.identify(image, (0, 0), "green")
    after = scene(246)
    if case == "copy":
        ImageDraw.Draw(after).ellipse((180, 140, 419, 299), fill="green")
    if case == "drift":
        after = scene(240, 155)
    if case == "wrong":
        after = scene(120)
    if case == "nochange":
        after = image
    if case == "resize":
        after = scene(240).resize((760, 470))
    if case == "replaced":
        after = scene(240, shape="rectangle")
    drag = Mock()
    monkeypatch.setattr(o.gestures, "drag", drag)
    monkeypatch.setattr(o.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        o.visual,
        "capture",
        Mock(
            side_effect=[
                (after, origin),
                (image if case == "transient" else after, origin),
            ]
        ),
    )
    if case == "snap":
        assert o.move(p, 1, item, "right")["displacement_pixels"] == 66
    else:
        with pytest.raises(NotConfirmed):
            o.move(p, 1, item, "right")
    drag.assert_called_once()
    assert drag.call_args.args[2]() == (-800, 20, -80, 490)


@pytest.mark.parametrize("shape", ["ellipse", "oval", "rectangle", "circle", "square"])
def test_shape_binding(shape):
    for kind in ("ellipse", "rectangle"):
        frame = scene(shape=kind)
        if shape == kind or (kind == "ellipse" and shape == "oval"):
            item = o.identify(frame, (0, 0), "green", shape)
            assert item.object_shape == shape
        else:
            with pytest.raises(Refused, match="requested shape"):
                o.identify(frame, (0, 0), "green", shape)


def test_missing():
    with pytest.raises(Refused, match="No matching"):
        o.identify(scene(), (0, 0), "red", "ellipse")


def crowded(dx=0, second_x=500, second_y=140, other="ellipse"):
    image = scene(180 + dx)
    getattr(ImageDraw.Draw(image), other)(
        (second_x, second_y, second_x + 119, second_y + 119), fill="green"
    )
    return image


@pytest.mark.parametrize("position,x", [("leftmost", 180), ("rightmost", 500)])
def test_extreme(position, x):
    frame = crowded()
    item = o.identify(frame, (0, 0), "green", "ellipse", position)
    assert item.rect[0] == x
    assert len(item.object_peers) == 1
    assert item.name == f"Move {position} green ellipse"


@pytest.mark.parametrize("position", ["", "topmost", "bottommost", "second"])
def test_never_guess_between_overlapping_projections(position):
    with pytest.raises(Refused):
        o.identify(crowded(), (0, 0), "green", "ellipse", position)


def test_staggered_rows_need_both_edges_and_a_visible_lead():
    frame = crowded(second_y=204)
    assert o.identify(frame, (0, 0), "green", "ellipse", "bottommost").rect[1] == 204
    assert o.identify(frame, (0, 0), "green", "ellipse", "topmost").rect[1] == 140
    with pytest.raises(Refused):
        o.identify(crowded(second_y=145), (0, 0), "green", "ellipse", "topmost")


@pytest.mark.parametrize("lead", [0, 1, 7, 8, 13, 22])
def test_large_staggered_circles_ignore_handle_jitter(lead):
    frame = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(frame)
    draw.ellipse((75, 100 + lead, 301, 326 + lead), fill="red")
    draw.ellipse((600, 100, 826, 326), fill="red")
    if lead < 8:
        with pytest.raises(Refused, match="Multiple"):
            o.identify(frame, (0, 0), "red", "circle", "topmost")
    else:
        item = o.identify(frame, (0, 0), "red", "circle", "topmost")
        assert item.rect == (600, 100, 827, 327)


def test_filter_shape_before_resolving_duplicates():
    frame = crowded(other="rectangle")
    assert o.identify(frame, (0, 0), "green", "ellipse").rect[0] == 180
    assert o.identify(frame, (0, 0), "green", "rectangle").rect[0] == 500
    with pytest.raises(Refused):
        o.identify(frame, (0, 0), "green")


@pytest.mark.parametrize(
    "case", ["ok", "handle", "moved", "changed", "missing", "extra", "wrong", "copied"]
)
def test_peer_motion(case):
    frame = crowded()
    item = o.identify(frame, (0, 0), "green", "ellipse", "leftmost")
    tile = o.mask(frame.crop(item.rect), "green")
    after = crowded(dx=70)
    draw = ImageDraw.Draw(after)
    if case == "handle":
        draw.rectangle((556, 138, 564, 140), fill="white")
    if case == "moved":
        after = crowded(dx=70, second_x=504)
    if case == "changed":
        draw.rectangle((550, 180, 570, 210), fill="#008a00")
    if case == "missing":
        after = scene(250)
    if case == "extra":
        draw.rectangle((40, 20, 120, 100), fill="green")
    if case == "wrong":
        after = crowded(second_x=560)
    if case == "copied":
        draw.ellipse(item.rect, fill="green")
    result = o.displacement(after, "green", item.rect, tile, (60, 0), item.object_peers)
    assert result == ((70, 0) if case in ("ok", "handle") else None)


def test_peer_change_invalidates_lookup():
    item = o.identify(crowded(), (0, 0), "green", "ellipse", "leftmost")
    live = o.identify(crowded(second_x=507), (0, 0), "green", "ellipse", "leftmost")
    with pytest.raises(Refused):
        o.validate(item, live)
