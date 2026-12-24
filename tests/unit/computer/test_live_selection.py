# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One read of the live row. No file, clipboard or selection change."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import ComputerError, Refused
from gaia.computer.providers.windows import grid_ocr, sheet_summary, spreadsheet


@pytest.mark.parametrize(
    "case",
    ["same", "covered", "no hit", "no cell", "no owner", "different owner"],
)
def test_cell_hit_never_reads_an_overlay_or_claims_a_selection_change(
    monkeypatch, case
):
    import ctypes
    import sys
    from ctypes import wintypes

    monkeypatch.setitem(
        sys.modules, "comtypes.automation", SimpleNamespace(VARIANT=ctypes.c_int)
    )
    ole, user = Mock(), Mock()
    monkeypatch.setattr(
        ctypes, "windll", SimpleNamespace(oleacc=ole, user32=user), raising=False
    )
    info = SimpleNamespace(hwnd=42)
    point = wintypes.POINT(-670, 160)
    user.WindowFromPoint.return_value = {
        "covered": 9,
        "no hit": 0,
    }.get(case, 8)
    user.GetAncestor.side_effect = lambda handle, mode: {
        8: 42,
        9: 51,
    }.get(getattr(handle, "value", handle), 0)

    def accessible(at, anchor, child):
        if case == "no cell":
            return 1
        anchor._obj.contents = ctypes.c_int(123)
        return 0

    def owner(anchor, window):
        if case == "no owner":
            return 1
        window._obj.value = 9 if case == "different owner" else 8
        return 0

    ole.AccessibleObjectFromPoint.side_effect = accessible
    ole.WindowFromAccessibleObject.side_effect = owner
    if case == "same":
        assert sheet_summary._cell_at(info, ctypes.c_int, point).contents.value == 123
    else:
        message = "covering" if case == "covered" else "couldn't verify the cell"
        with pytest.raises(Refused, match=message):
            sheet_summary._cell_at(info, ctypes.c_int, point)
    if case in ("covered", "no hit"):
        ole.AccessibleObjectFromPoint.assert_not_called()
    user.WindowFromPoint.assert_called_once_with(point)


@pytest.mark.parametrize(
    "prompt,fields,formula",
    [
        (
            "In Dispatch.xlsx, which team is on the selected row, and what formula is in the selected cell? Just check, don't change anything.",
            ("team",),
            True,
        ),
        (
            "What is the formula in the selected cell and what is the status of the active row in Sales.ods?",
            ("status",),
            True,
        ),
        (
            "In Calc, what are the category, item code and sales_tax for the active record? No edits.",
            ("category", "item code", "sales_tax"),
            False,
        ),
        (
            "Which region is in the highlighted row in The Orders.xlsx? Read-only.",
            ("region",),
            False,
        ),
    ],
)
def test_complete_row_question(prompt, fields, formula):
    assert spreadsheet.selected_fields(prompt) == (fields, formula)
    assert not spreadsheet.asks_for_selected_formula(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "In Done.xlsx, what is the selected cell formula and value?",
        "In Sales.ods, what status is on the selected row? Then save it.",
        "In Sales.ods, which amount is in the previous row?",
        "What is the team or department on the selected row?",
        "What are the team and edit status for the selected row?",
        "What is A1? Which team is on the selected row?",
        "What is the formula in the active cell and which team is on the selected row and what does the formula bar show?",
        "Which team is on the selected row? Just check, then open it.",
        "Which a, b, c, d and e are on the active row?",
    ],
)
def test_other_or_partial_requests_are_not_answered_as_row_reads(prompt):
    assert spreadsheet.selected_fields(prompt) is None


def test_frozen_headers_need_both_vertical_edges_and_a_fresh_cell_address():
    frame = Image.new("RGB", (720, 280), "white")
    pen = ImageDraw.Draw(frame)
    pen.rectangle((10, 102, 40, 150), fill="blue")
    pen.rectangle((19, 120, 24, 132), fill="white")
    pen.line((64, 151, 202, 151), "blue", width=2)
    pen.line((206, 102, 206, 151), "blue", width=2)
    with pytest.raises(ComputerError):
        spreadsheet._selected(frame, 85, check_lower_edge=True)
    pen.line((64, 102, 64, 151), "blue", width=2)
    with pytest.raises(ComputerError):
        spreadsheet._selected(frame, 85)
    assert spreadsheet._selected(frame, 85, check_lower_edge=True) == (
        102,
        151,
        64,
        208,
    )


@pytest.mark.parametrize(
    "rect", [(0, 5, 12, 17), (3, 6, 33, 18), (4, 0, 22, 14), (9, 10, 26, 23)]
)
def test_clipped_fields_are_refused_even_when_both_reads_would_agree(monkeypatch, rect):
    image = Image.new("RGB", (34, 24), "white")
    ImageDraw.Draw(image).rectangle(rect, fill="black")
    read = Mock()
    monkeypatch.setattr(grid_ocr.visual, "_lines", read)
    with pytest.raises(ComputerError, match="full cells"):
        grid_ocr._read(image, [(0, 0, 34, 24)], 20)
    read.assert_not_called()


def live_grid(monkeypatch, *, visual_only=False, last_heading="Other"):
    image = Image.new("RGB", (500, 220), "white")
    for x in (41, 81, 121):
        image.putpixel((x, 73), (0, 0, 0))
    info = SimpleNamespace(hwnd=902)
    ui = SimpleNamespace(cancel=Mock())
    calls = []

    def table(target, selection):
        assert target == info
        assert selection[1] == (-340, 7)
        if visual_only:
            return None

        def read(x, y, row):
            assert y == (73 if row == "1" else sum(selection[3][:2]) // 2)
            col = {41: "D", 81: "H", 121: "E"}[x]
            calls.append((col, row))
            return col, {
                ("D", "1"): "Region",
                ("H", "1"): "Net_sales",
                ("E", "1"): last_heading,
                ("D", "7"): "North",
                ("H", "7"): "1,004",
            }.get((col, row))

        return "Report", "C", "7", read

    monkeypatch.setattr(sheet_summary, "_visible_table", table)
    monkeypatch.setattr(
        spreadsheet, "_formula_boxes", lambda frame: [(220, 18, 467, 44)]
    )
    monkeypatch.setattr(
        spreadsheet, "_selected", Mock(return_value=(101, 122, 154, 241))
    )
    headers = [(x - 16, 63, x + 16, 83) for x in (41, 81, 121)]
    monkeypatch.setattr(grid_ocr, "_grid", lambda *args: (([None] * 3) + headers, []))
    provider = SimpleNamespace(_com=lambda fn: fn(ui))

    def ask(names=("region",), formula=False, recapture=image.copy):
        return sheet_summary.selected_row(
            provider, info, image, (-340, 7), (names, formula), recapture
        )

    return ask, calls


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_ink_without_a_readable_heading_could_hide_a_duplicate(monkeypatch, empty):
    ask, calls = live_grid(monkeypatch, last_heading=empty)
    with pytest.raises(Refused, match="unique column heading"):
        ask()
    assert calls == [("D", "1"), ("H", "1"), ("E", "1")]


def test_live_only_queries_requested_data_cells_and_identifies_mixed_sources(
    monkeypatch,
):
    ask, calls = live_grid(monkeypatch)
    assert ask(("net sales", "region")) == (
        "Row 7 · Net_sales is 1,004 · Region is North",
        "Windows accessibility",
    )
    assert [(col, row) for col, row in calls if row != "1"] == [
        ("H", "7"),
        ("D", "7"),
    ] * 2
    monkeypatch.setattr(spreadsheet, "selected_formula", lambda *args: "=A7-B7")
    assert ask(formula=True) == (
        "Row 7 · Region is North · C7 contains =A7-B7",
        "Windows OCR",
    )


@pytest.mark.parametrize(
    "case",
    ["cell", "row", "tab", "value", "heading", "duplicate", "moved", "protected"],
)
def test_changed_or_unverifiable_sheet_never_returns_part_of_the_answer(
    monkeypatch, case
):
    ask, _ = live_grid(monkeypatch)
    first = sheet_summary._visible_table
    reads = 0

    def table(*args, **kwargs):
        nonlocal reads
        reads += 1
        tab, col, row, cell = first(*args, **kwargs)
        if reads == 1:
            return tab, col, row, cell

        def changed(x, y, number):
            letter, value = cell(x, y, number)
            if case == "duplicate" and (letter, number) == ("E", "1"):
                return letter, "REGION"
            if case == "heading" and (letter, number) == ("D", "1"):
                return letter, "District"
            if case == "protected" and number != "1":
                raise Refused("Not visible")
            if case == "value" and number != "1":
                return letter, "South"
            return letter, value

        return (
            "Other" if case == "tab" else tab,
            "A" if case == "cell" else col,
            "8" if case == "row" else row,
            changed,
        )

    monkeypatch.setattr(sheet_summary, "_visible_table", table)
    if case == "moved":
        spreadsheet._selected.side_effect = [(101, 122, 154, 241), (103, 124, 154, 241)]
    with pytest.raises(ComputerError):
        ask()


@pytest.mark.parametrize("disagree", [False, True])
def test_pixel_grid_requires_matching_reads_at_two_scales(monkeypatch, disagree):
    ask, _ = live_grid(monkeypatch, visual_only=True)
    first = ("C", "7", {2: "Region"}, {2: "North"})
    second = ("C", "7", {2: "Region"}, {2: "South"}) if disagree else first
    read = Mock(side_effect=[first, second])
    monkeypatch.setattr(grid_ocr, "visible_row", read)
    if disagree:
        with pytest.raises(Refused, match="changed"):
            ask()
    else:
        assert ask() == ("Row 7 · Region is North", "Windows OCR")
    assert [call.args[4] for call in read.call_args_list] == [20, 27]
    assert read.call_args_list[0].args[0] is not read.call_args_list[1].args[0]


def visible_grid():
    image = Image.new("RGB", (520, 245), "#222")
    pen = ImageDraw.Draw(image)
    pen.rectangle((0, 71, 519, 71), fill="white")
    pen.rectangle((0, 98, 519, 98), fill="white")
    pen.rectangle((5, 160, 39, 185), fill="blue")
    pen.rectangle((161, 51, 279, 70), fill="blue")
    pen.rectangle((159, 160, 281, 185), outline="blue")
    for x in (40, 400):
        pen.line((x, 51, x, 70), fill="white")
    return image


def test_readable_duplicate_past_last_divider_refuses_the_entire_grid():
    image = visible_grid()
    pen = ImageDraw.Draw(image)
    for x, title in [(302, "Z"), (435, "AA")]:
        pen.text((x, 53), title, fill="white")
        pen.text((x, 76), "Team", fill="white")
    with pytest.raises(ComputerError, match="full cells"):
        grid_ocr._grid(image, (230, 13, 489, 42), (160, 185, 159, 282))


def test_image_layout_separates_abutting_columns(monkeypatch):
    image = visible_grid()
    reads = Mock(
        side_effect=[["1", "4", "b", "Department", "Count", "Team"], ["North", "26"]]
    )
    monkeypatch.setattr(grid_ocr, "_read", reads)
    assert grid_ocr.visible_row(
        image,
        (230, 13, 489, 42),
        (160, 185, 159, 282),
        ("Team", "Count"),
        20,
        sheet_summary._requested_columns,
    ) == ("B", "4", {2: "Team", 1: "Count"}, {2: "North", 1: "26"})
    team, count = reads.call_args_list[1].args[1]
    assert team[0] > count[2]


def test_visual_grid_rejects_hidden_header_and_blank_values(monkeypatch):
    monkeypatch.setattr(grid_ocr, "_grid", lambda *args: ([], [(40, 120)]))
    for row_one in ("12", "1"):
        mock = Mock(side_effect=[[row_one, "19", "F", "Quantity"], [""]])
        monkeypatch.setattr(grid_ocr, "_read", mock)
        with pytest.raises(ComputerError, match="full cells"):
            grid_ocr.visible_row(
                None,
                None,
                (80, 100, 39, 122),
                ("Quantity",),
                20,
                sheet_summary._requested_columns,
            )
        assert mock.call_count == (2 if row_one == "1" else 1)


def test_duplicate_across_z_and_aa_never_selects_the_first_match(monkeypatch):
    ask, _ = live_grid(monkeypatch)
    lookup = Mock(
        return_value=(
            "Report",
            "Z",
            "7",
            lambda x, y, row: (
                {41: "Z", 81: "AA", 121: "AB"}[x],
                "Team" if x != 121 else "Branch",
            ),
        )
    )
    monkeypatch.setattr(sheet_summary, "_visible_table", lookup)
    with pytest.raises(ComputerError, match="unique column"):
        ask(("team",))


def test_missing_ocr_for_inked_heading_can_hide_duplicate(monkeypatch):
    image = Image.new("RGB", (130, 28), "white")
    for x in (8, 72):
        ImageDraw.Draw(image).text((x, 4), "Team", fill="black")
    one = [[("Team", SimpleNamespace(y=22, height=12))]]
    monkeypatch.setattr(grid_ocr.visual, "_lines", lambda image: (one, image.size))
    with pytest.raises(ComputerError, match="full cells"):
        grid_ocr._read(image, [(0, 0, 63, 28), (65, 0, 129, 28)], 20)


@pytest.mark.parametrize("x", [20, 292])
def test_last_capture_checks_both_address_and_formula_when_row_fields_unchanged(
    monkeypatch, x
):
    ask, _ = live_grid(monkeypatch)
    ink = Image.new("L", (80, 16), 0)
    monkeypatch.setattr(
        spreadsheet, "_formula_crop", lambda frame: (ink, ink, (220, 18, 467, 44))
    )
    monkeypatch.setattr(spreadsheet, "_equals_glyph", lambda mask: True)
    monkeypatch.setattr(
        grid_ocr.visual, "_lines", lambda tile: ([[("=A7-B7", None)]], tile.size)
    )
    fresh = Image.new("RGB", (500, 220), "white")
    for cx in (41, 81, 121):
        fresh.putpixel((cx, 73), (0, 0, 0))
    fresh.putpixel((x, 24), (0, 0, 0))
    capture = Mock(return_value=fresh)
    with pytest.raises(ComputerError, match="formula bar"):
        ask(formula=True, recapture=capture)
    capture.assert_called_once_with()
