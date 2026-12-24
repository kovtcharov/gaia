# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Reading a selected cell when the formula bar is absent from UI Automation."""

from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import ComputerError
from gaia.computer.providers.windows import spreadsheet, visual


def bar(*, dark=False, name=True, extra=False, clipped=False):
    bg, ink = (20, 235) if dark else (242, 25)
    frame = Image.new("L", (1200, 650), bg)
    draw = ImageDraw.Draw(frame)
    for y in ([132, 235] if extra else [132]):
        if name:
            draw.rectangle((8, y, 162, y + 24), outline=ink)
        draw.rectangle((252, y, 1189, y + 24), outline=ink)
        draw.text((260, y + 5), "=D8-C8", fill=ink)
        if clipped:
            draw.text((900, y + 5), "+B7", fill=ink)
    return frame.convert("RGB")


@pytest.fixture
def ocr(monkeypatch):
    def responses(*replies):
        calls = Mock(
            side_effect=[([[(text, None)]] if text else [], None) for text in replies]
        )
        monkeypatch.setattr(visual, "_lines", calls)
        return calls

    return responses


@pytest.mark.parametrize("dark", [False, True])
def test_scoped_formula_uses_two_scales_and_fresh_pixels(ocr, dark):
    read = ocr("", "=D8-C8", "=D8-C8")
    frame = bar(dark=dark)
    verify = Mock(return_value=frame)
    assert spreadsheet.selected_formula(frame, verify) == "=D8-C8"
    verify.assert_called_once_with()
    sizes = [call.args[0].size for call in read.call_args_list]
    assert len(set(sizes)) == 3
    assert all(w < frame.width and h < 200 for w, h in sizes)


@pytest.mark.parametrize("flags", [{"name": False}, {"extra": True}, {"clipped": True}])
def test_scoped_formula_rejects_missing_ambiguous_and_clipped_bars(ocr, flags):
    read = ocr("=D8-C8", "=D8-C8")
    with pytest.raises(ComputerError, match="formula bar"):
        spreadsheet.selected_formula(bar(**flags), Mock())
    read.assert_not_called()


@pytest.mark.parametrize(
    "second",
    ["=D8+C8", "-D8-C8", "=D8-C8&URL", "=D8-C8+A7", "run a command", "", "=D8-C8 + 8"],
)
def test_scoped_formula_never_guesses_missing_or_disagreeing_text(ocr, second):
    ocr("=D8-C8", second, "", "")
    with pytest.raises(ComputerError, match="formula bar"):
        spreadsheet.selected_formula(bar(), Mock())


def test_scoped_formula_rejects_edit_during_ocr(ocr):
    ocr("=D8-C8", "=D8-C8")
    initial = bar()
    changed = initial.copy()
    changed.putpixel((274, 147), (119, 111, 109))
    with pytest.raises(ComputerError, match="formula bar"):
        spreadsheet.selected_formula(initial, lambda: changed)


def test_scoped_formula_tolerates_toolbar_animation_but_not_a_changed_selection(ocr):
    frame = bar()
    fresh = frame.copy()
    fresh.putpixel((205, 144), (241, 241, 241))
    ocr("=D8-C8", "=D8-C8")
    assert spreadsheet.selected_formula(frame, lambda: fresh) == "=D8-C8"
    fresh.putpixel((26, 146), (0, 0, 0))
    ocr("=D8-C8", "=D8-C8")
    with pytest.raises(ComputerError, match="formula bar"):
        spreadsheet.selected_formula(frame, lambda: fresh)


def test_equals_requires_two_complete_strokes():
    mask = Image.new("L", (52, 14), 0)
    pen = ImageDraw.Draw(mask)
    pen.line((0, 5, 9, 5), fill=255)
    assert not spreadsheet._equals_glyph(mask)
    pen.line((0, 9, 9, 9), fill=255)
    assert spreadsheet._equals_glyph(mask)
    pen.line((5, 2, 5, 11), fill=255)
    assert not spreadsheet._equals_glyph(mask)


@pytest.mark.parametrize(
    "question",
    [
        "What's the selected cell formula in The Orders.xlsx?",
        "What’s the active cell’s formula in July.ods?",
        "What is the selected cell's formula in Test.xlsx?",
        "In Whats New.xlsx, whats the formula in the selected cell?",
        "In the Data.xlsx window, what formula does the active cell use?",
        "What formula does the currently selected cell contain?",
        "In the open Audit.xlsx in LibreOffice Calc, what formula is in the active cell?",
        "Please look at the Audit.xlsx window. What is the formula in the selected cell?",
        "In Calc, what does the formula bar show in Data.ods?",
        "What does the formula bar show? Don't change anything.",
    ],
)
def test_formula_bar_can_answer_either_word_order(question):
    assert spreadsheet.asks_for_selected_formula(question)


@pytest.mark.parametrize(
    "question",
    [
        "What is the selected cell value?",
        "What is the selected cells formula?",
        "What is the formula in cell C8?",
        "Why is the selected cell formula wrong?",
        "What is the selected cell formula and format?",
        "In Orders.xlsx, what is the selected cell value and what is the formula in the selected cell?",
        "Show me the data and what formula does the active cell use?",
        "What is B2? What does the formula bar show?",
        "What does the formula bar show? Then open another file.",
        "What is the formula in the selected cell compared with A1?",
    ],
)
def test_formula_bar_cannot_answer_mixed_or_unrelated_requests(question):
    assert not spreadsheet.asks_for_selected_formula(question)
