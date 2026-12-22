# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise the image path with deterministic OCR responses."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import ComputerError
from gaia.computer.providers.windows import icons, visual


def line(text, x=40, y=20):
    return [(text, SimpleNamespace(x=x, y=y, width=20, height=12))]


def frame(count=1):
    image = Image.new("RGB", (280, 300), "white")
    draw = ImageDraw.Draw(image)
    for i in range(count):
        draw.rectangle((82, 70 + i * 28, 110, 77 + i * 28), fill="#999999")
    return image


@pytest.mark.parametrize("faint", ["Undo", "Urdo", "Redo"])
def test_faint_text_can_only_veto_a_click(monkeypatch, faint):
    image = frame()
    reader = Mock(
        side_effect=[
            ([line("Undo")], image.size),
            ([], image.size),
            ([line(faint)], image.size),
        ]
    )
    monkeypatch.setattr(visual, "_lines", reader)
    if faint == "Redo":
        assert visual.read(image, (-300, 50), "Undo") == visual.Label(
            "Undo", (-260, 70, -240, 82), True
        )
    else:
        with pytest.raises(ComputerError, match="More than one"):
            visual.read(image, (-300, 50), "Undo")
    assert reader.call_count == 3


def test_lots_of_fine_print_has_fixed_ocr_budget(monkeypatch):
    image = frame(8)
    reader = Mock(side_effect=[([line("Save")], image.size)] + [([], image.size)] * 3)
    monkeypatch.setattr(visual, "_lines", reader)
    assert visual.read(image, (0, 0), "Save").standalone
    assert reader.call_count == 4


def test_low_contrast_retry_maps_back_to_original_window(monkeypatch):
    image = frame(0)
    reader = Mock(
        side_effect=[
            ([], image.size),
            ([line("Export")], (560, 600)),
        ]
    )
    monkeypatch.setattr(visual, "_lines", reader)
    assert visual.read(image, (-150, 80), "Export") == visual.Label(
        "Export", (-130, 90, -120, 96), True
    )
    assert reader.call_args.args[0].size == (560, 600)


def test_enhancement_never_promotes_a_substring(monkeypatch):
    image = frame(0)
    reader = Mock(return_value=([line("Save") + line("as", 65)], image.size))
    monkeypatch.setattr(visual, "_lines", reader)
    assert not visual.read(image, (0, 0), "Save").standalone
    reader.assert_called_once()


@pytest.mark.parametrize(
    "location,dimensions,expected",
    [
        ("top toolbar", (601, 100), (-760, 110, -700, 130)),
        ("bottom status bar", (601, 101), (-760, 311, -700, 331)),
        ("bottom toolbar", (601, 101), (-760, 311, -700, 331)),
        ("left sidebar", (200, 302), (-800, 150, -780, 211)),
        ("right sidebar", (201, 302), (-400, 150, -380, 211)),
    ],
)
def test_icon_region_maps_once_to_desktop(monkeypatch, location, dimensions, expected):
    image = Image.new("RGB", (601, 302), "white")
    reader = Mock(side_effect=[{"bbox_2d": [100, 200, 200, 400]}, "YES"])
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(image, (-820, 90), location + " search") == expected
    region, prompt = reader.call_args_list[0].args
    assert region.size == dimensions
    assert "search" in prompt and location not in prompt


def test_region_excludes_identical_icon_outside_but_never_expands_on_miss(monkeypatch):
    image = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(image)
    for y in (40, 240):
        draw.ellipse((46, y + 6, 74, y + 34), fill="red")
    reader = Mock(side_effect=[{"bbox_2d": [100, 400, 200, 800]}, "YES", {}])
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(image, (0, 0), "top toolbar record") == (40, 40, 80, 80)
    assert icons.locate(image, (0, 0), "top toolbar absent") is None
    assert reader.call_count == 3


def test_icon_verification_preserves_edges_and_excludes_neighbor(monkeypatch):
    image = Image.new("RGB", (400, 200), "red")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 79, 59), fill="black")
    # Thin edge details distinguish a symbol from a plain centered line.
    draw.line((40, 50, 79, 50), fill="white", width=3)
    draw.line((60, 40, 60, 59), fill="white", width=3)
    reader = Mock(side_effect=[{"bbox_2d": [100, 200, 200, 300]}, "YES"])
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(image, (40, -10), "plus") == (80, 30, 120, 50)
    patch, question = reader.call_args.args
    assert patch.size == (168, 168)
    left, top, right, bottom = patch.getbbox()
    assert (left, right, bottom - top) == (21, 147, 63)
    assert abs(top - (168 - bottom)) <= 1  # odd leftover pixel
    red, green, blue = patch.split()
    assert red.tobytes() == green.tobytes() == blue.tobytes()
    assert "plus" in question


def test_repeated_glyph_vetoes_even_a_confident_prediction(monkeypatch):
    image = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(image)
    for x, y in [(40, 40), (210, 120)]:
        draw.ellipse((x + 6, y + 6, x + 34, y + 34), fill="red")
    box = {"bbox_2d": [100, 200, 200, 400]}
    reader = Mock(side_effect=[box, box, "YES"])
    monkeypatch.setattr(icons, "_read_image", reader)
    with pytest.raises(ComputerError, match="Repeated icon"):
        icons.locate(image, (-100, 60), "Record")
    reader.assert_called_once()
    draw.rectangle((210, 120, 250, 160), fill="white")
    assert icons.locate(image, (-100, 60), "Record") == (-60, 100, -20, 140)


@pytest.mark.parametrize("second", [None, "NO", "YES or NO", "yes"])
def test_zoom_can_only_confirm_the_original_point(monkeypatch, second):
    image = Image.new("RGB", (1200, 400), "white")
    ImageDraw.Draw(image).rectangle((590, 190, 610, 210), fill="black")
    reader = Mock(side_effect=[{"bbox_2d": [485, 450, 515, 550]}, second])
    monkeypatch.setattr(icons, "_read_image", reader)
    if second == "yes":
        assert icons.locate(image, (-1200, 30), "Stop") == (-618, 210, -582, 250)
    else:
        with pytest.raises(ComputerError, match="closer view"):
            icons.locate(image, (-1200, 30), "Stop")
    assert reader.call_count == 2
    assert reader.call_args.args[0].size == (168, 168)


@pytest.mark.parametrize("case", ["same", "neighbor", "absent", "malformed", "unscoped"])
def test_icon_zoom_never_redirects_to_a_neighbor(monkeypatch, case):
    image = Image.new("RGB", (1200, 400), "white")
    # 400x400 sidebar. Original point (100, 100) is (64, 64) in the zoom.
    original = {"bbox_2d": [225, 225, 275, 275]}
    replies = {
        "same": {"bbox_2d": [390, 400, 610, 600]},
        "neighbor": {"bbox_2d": [390, 710, 610, 900]},
        "absent": {},
        "malformed": {"bbox_2d": [1, 2]},
    }
    reader = Mock(side_effect=[original, "NO", replies.get(case)])
    monkeypatch.setattr(icons, "_read_image", reader)
    label = "menu" if case == "unscoped" else "left sidebar menu"
    with pytest.raises(ComputerError) as error:
        icons.locate(image, (-700, 80), label)
    if case == "same":
        assert isinstance(error.value, icons.PartialIcon)
        assert error.value.rect == (-610, 170, -590, 190)
    else:
        assert not isinstance(error.value, icons.PartialIcon)
    assert reader.call_count == (2 if case == "unscoped" else 3)


@pytest.mark.parametrize("duplicate", [True, False])
def test_tiny_repeated_corner_requires_a_unique_full_icon_and_a_peer(
    monkeypatch, duplicate
):
    image = Image.new("RGB", (1200, 400), "white")
    draw = ImageDraw.Draw(image)
    for x in (100, 200):
        draw.line((x - 8, 100, x + 6, 100), fill="black", width=2)
        if x == 100 or duplicate:
            draw.line((x - 7, 88, x - 7, 106), fill="black", width=2)
    reader = Mock(
        side_effect=[
            {"bbox_2d": [235, 235, 265, 265]},
            {"bbox_2d": [375, 375, 625, 625]},
        ]
    )
    monkeypatch.setattr(icons, "_read_image", reader)
    with pytest.raises(ComputerError) as failure:
        icons.locate(image, (-100, 50), "left sidebar files")
    assert reader.call_count == 2
    if duplicate:
        assert "Repeated icon" in str(failure.value)
    else:
        assert isinstance(failure.value, icons.PartialIcon)
        assert failure.value.rect == (-6, 144, 6, 156)


@pytest.mark.parametrize("variant", ["valid", "flat", "close", "shifted", "outside"])
def test_merged_workspace_strip(monkeypatch, variant):
    image = frame()
    if variant != "flat":
        ImageDraw.Draw(image).rectangle((14, 35, 46, 57), fill="gray")
    first = line("Start", 26 if variant == "close" else 20, 40)
    tab = line("Stage", 60, 40)
    lines = [
        first + tab,
        line("Next", 100, 40),
        line("End", 300 if variant == "outside" else 140, 40),
    ]
    hit = visual.match(lines, "Stage", (-30, 20), image.size, image.size)
    other = line("Stage", 64 if variant == "shifted" else 60, 40)
    monkeypatch.setattr(visual, "_lines", lambda _: ([other], image.size))
    assert visual._tab_strip(image, (-30, 20), hit, lines, image.size) == (
        variant == "valid"
    )


@pytest.mark.parametrize(
    "prefix, height, offset, valid",
    [
        ("E_:", 6, 0, True),
        ("Not", 6, 0, False),
        ("•", 12, 0, False),
        ("•", 6, 5, False),
    ],
)
def test_dropdown_status_only_confirms_with_matching_zoom(
    monkeypatch, prefix, height, offset, valid
):
    image = frame()
    arrow = line("v", 112)
    arrow[0][1].height = height
    row = (
        line(prefix, 12)
        + line("Edit", 60)
        + line("Mode", 85)
        + arrow
        + line("View", 155)
    )
    monkeypatch.setattr(visual, "_lines", lambda _: ([row], image.size))
    zoom = Mock(
        return_value=visual.Label("Edit Mode", (60 + offset, 20, 105, 32), False)
    )
    monkeypatch.setattr(visual, "read_small_label", zoom)
    args = image, (0, 0), "Edit Mode"
    assert visual.read(*args, whole_line=True) is None
    assert visual.read(*args, whole_line=True, verify=True, presence_only=True) is None
    assert not visual.read(*args).standalone
    zoom.assert_not_called()
    assert bool(visual.read(*args, whole_line=True, verify=True)) == valid
