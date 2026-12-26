# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Geometry and agreement tests for reading lettered grids from pixels."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import ComputerError
from gaia.computer.providers.windows import icons
from gaia.computer.providers.windows import visual_grid as grid


def frame(x=36, top=90, step=20):
    image = Image.new("RGB", (840, 510), "white")
    pen = ImageDraw.Draw(image)
    bottom = top + step * 7
    for y in range(top + step, bottom + 1, step):
        pen.line((x, y, x + 740, y), fill="#cccccc")
    for col in range(1, 10):
        pen.line((x + 78 * col, top + 1, x + 78 * col, bottom), fill="#cccccc")
    return image


@pytest.mark.parametrize("x,top,step", [(36, 90, 20), (5, 48, 14), (89, 152, 32)])
def test_locates_rules_in_window_space(x, top, step):
    im = frame(x, top, step)
    assert grid._grid(im) == ([x + i * 78 for i in range(10)], top, step, 7)
    ImageDraw.Draw(im).line((x, top + step * 2, x + 740, top + step * 2), fill="white")
    assert grid._grid(im) is None


def test_selected_first_cell_needs_both_remaining_rules():
    image = frame()
    expected = grid._grid(image)
    pen = ImageDraw.Draw(image)
    pen.rectangle((36, 150, 116, 170), outline="blue")
    pen.line((114, 150, 114, 170), fill="blue")
    assert grid._grid(image) == expected
    pen.line((117, 170, 776, 170), fill="white")
    assert grid._grid(image) is None


def test_column_ignores_overlap_and_rescales_ocr_boxes(monkeypatch):
    def lines(tile):
        # Interior spans x = 16..94 before enlargement.
        def word(text, x, y):
            return text, SimpleNamespace(x=x * 4, y=y * 4, width=16, height=28)

        return [[word("left", 3, 5), word("Target", 23, 25), word("right", 100, 25)]], (
            tile.width * 2,
            tile.height * 2,
        )

    monkeypatch.setattr(grid.visual, "_lines", lines)
    image = frame()
    ImageDraw.Draw(image).rectangle((121, 116, 124, 122), fill="black")
    values = grid._column(image, [36, 114, 192], 90, 20, 7, 1, 2)
    assert values == ["", "Target", "", "", "", "", ""]


def test_phrase_requires_full_ink_coverage():
    cell = Image.new("RGB", (80, 20), "white")
    pen = ImageDraw.Draw(cell)
    pen.rectangle((3, 4, 24, 14), fill="black")
    pen.rectangle((32, 4, 55, 14), fill="black")
    words = [(32, 56, "Leak"), (3, 25, "Water")]
    assert grid._phrase(cell, words) == "Water Leak"
    assert not grid._phrase(cell, words[:1])
    assert not grid._phrase(cell, words[1:])
    pen.point((79, 8), fill="black")
    assert not grid._phrase(cell, words + [(78, 80, "X")])


@pytest.mark.parametrize("target,expected", [(0, 0), (22, 10), (39, 19)])
def test_underlined_retry_rebases_row_in_tall_window(monkeypatch, target, expected):
    image = Image.new("RGB", (320, 880), "white")
    for i in range(28):
        image.putpixel((120 + i, 56 + target * 20 + (0, 1, 2, 1)[i % 4]), (255, 90, 90))

    def column(strip, edges, top, step, count, index, factor, *, cleaned):
        assert strip.height == 400 and count == 20
        assert strip.getpixel((22, 16 + expected * step)) == (255, 255, 255)
        values = ["OTHER"] * count
        values[expected] = "ABCD"
        return values

    monkeypatch.setattr(grid, "_column", column)
    assert grid._underlined_code(image, [36, 114, 192], 40, 20, 40, 1, target) == "ABCD"


@pytest.mark.parametrize("case", ["wave", "straight", "gap", "disagree", "number"])
def test_only_retry_wavy_spellcheck_marks_on_copy(monkeypatch, case):
    image = frame()
    for i in range(28):
        if case == "gap" and i == 14:
            continue
        depth = 0 if case == "straight" else (0, 1, 2, 1)[i % 4]
        image.putpixel((120 + i, 106 + depth), (255, 90, 90))
    before = image.tobytes()
    calls = []

    def column(strip, edges, top, step, count, index, factor, *, cleaned):
        calls.append(factor)
        assert cleaned and strip.getpixel((22, 16)) == (255, 255, 255)
        if case == "number":
            return ["321"]
        return ["XYZ" if case == "disagree" and factor == 2 else "ABC"]

    monkeypatch.setattr(grid, "_column", column)
    result = grid._underlined_code(image, [36, 114, 192], 90, 20, 7, 1, 0)
    assert result == ("ABC" if case == "wave" else "")
    assert calls == ([] if case in ("straight", "gap") else [1, 2])
    assert image.tobytes() == before


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "duplicate",
        "missing",
        "moved",
        "wrong",
        "letter",
        "blank",
        "unreadable",
        "offscreen",
    ],
)
def test_exact_visible_cell_never_falls_back_to_visual_guess(monkeypatch, case):
    monkeypatch.setattr(
        icons, "_read_image", Mock(side_effect=AssertionError("unverified model read"))
    )

    def letters(tile):
        return [[("ABCXEFGHI" if case == "letter" else "ABCDEFGHI", None)]], tile.size

    monkeypatch.setattr(grid.visual, "_lines", letters)

    def column(im, edges, top, step, count, index, factor):
        assert index in (0, 7)
        if not index:
            ids = [str(2000 + n) for n in range(count)]
            if case == "duplicate":
                ids[1] = "2003"
            if case == "missing":
                ids[3] = "9876"
            if case == "unreadable":
                ids[0] = ""
            if case == "moved" and factor == 3:
                ids[2], ids[3] = ids[3], ids[2]
            return ids
        values = ["11004"] * count
        if case == "wrong" and factor == 3:
            values[3] = "11009"
        if case == "blank":
            values[3] = ""
        return values

    monkeypatch.setattr(grid, "_column", column)
    question = "What is in column H for record 2003?"
    if case == "ok":
        assert icons.describe(frame(), question) == "Record 2003 · column H · 11004"
    else:
        if case == "offscreen":
            question = question.replace("column H", "column Z")
        with pytest.raises(ComputerError):
            icons.describe(frame(), question)


def test_unrelated_requests_do_not_scan_grid(monkeypatch):
    monkeypatch.setattr(grid, "_grid", Mock(side_effect=AssertionError))
    assert grid.read(frame(), "What is the price of item 2003?") is None
    assert grid.read(frame(), "Is column H visible?") is None
    with pytest.raises(ComputerError):
        grid.read(frame(), "What is in column H for record 2003 and record 2005?")
