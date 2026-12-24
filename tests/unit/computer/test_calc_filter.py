# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gaia.computer.errors import Refused
from gaia.computer.providers.windows.calc_filter import (
    _active_value,
    _filter_state,
    _popup,
    _row_mask,
    _scan,
)
from gaia.computer.providers.windows.controls import Identity


def ranges(text):
    source = Mock()
    result = source.queryVisibleCells.return_value
    result.getCount.return_value = len(text.split(","))
    result.getRangeAddressesAsString.return_value = text
    return source


@pytest.mark.parametrize("text", ["T.B2:B5", "T.A2:A3,T.A3", "T.A1", "T.A6", "T.A4:A2"])
def test_rejects_ambiguous_or_out_of_range_visibility(text):
    with pytest.raises(Refused):
        _row_mask(ranges(text).queryVisibleCells(), "A", 4)


def active_filter(value):
    model = Mock()
    tables = model.getPropertyValue.return_value
    db = tables.getByTable.return_value
    db.AutoFilter = True
    db.getDataArea.return_value = SimpleNamespace(
        Sheet=0, StartColumn=0, StartRow=0, EndRow=4, EndColumn=0
    )
    desc = db.getFilterDescriptor.return_value
    desc.ContainsHeader = True
    desc.CopyOutputData = desc.IsCaseSensitive = False
    desc.SkipDuplicates = desc.UseRegularExpressions = False
    criterion = SimpleNamespace(
        Field=0,
        Operator=2,
        Values=[SimpleNamespace(StringValue=value, IsNumeric=False)],
    )
    desc.getFilterFields3.return_value = [criterion]
    return model, db, desc, criterion


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "partial",
        "sheet",
        "other",
        "multiple",
        "numeric",
        "regex",
        "operator",
        "values",
    ],
)
def test_only_replace_one_exact_text_filter_on_same_table(case):
    model, db, desc, criterion = active_filter("East")
    if case == "missing":
        model.getPropertyValue.return_value.hasByTable.return_value = False
    elif case == "partial":
        db.getDataArea.return_value.EndRow = 3
    elif case == "sheet":
        db.getDataArea.return_value.Sheet = 1
    elif case == "other":
        criterion.Field = 1
    elif case == "multiple":
        desc.getFilterFields3.return_value.append(criterion)
    elif case == "numeric":
        criterion.Values[0].IsNumeric = True
    elif case == "regex":
        desc.UseRegularExpressions = True
    elif case == "operator":
        criterion.Operator = 3
    elif case == "values":
        criterion.Values *= 2
    with pytest.raises(Refused, match="hidden"):
        _active_value(model, SimpleNamespace(Sheet=0, EndRow=4, EndColumn=0), 0)


@pytest.mark.parametrize(
    "shown,done",
    [("T.A2:A5", False), ("T.A2,T.A4", True), ("T.A3,T.A5", None)],
)
def test_filter_verifies_indices_not_just_count(shown, done):
    tab = Mock()
    tab.createCursor.return_value.getRangeAddress.return_value = SimpleNamespace(
        Sheet=0, EndRow=4, EndColumn=0
    )
    source = ranges(shown)
    source.findAll.return_value = ranges("T.A2,T.A4").queryVisibleCells()
    header = Mock()
    header.getDataArray.return_value = (("Team",),)
    tab.getCellRangeByPosition.side_effect = [header, source, source]
    model = active_filter("West")[0]
    if done is None:
        with pytest.raises(Refused, match="hidden"):
            _scan(tab, "Team", "West", lambda: None, model)
    else:
        _, col, mask, prior = _scan(tab, "team", "West", lambda: None, model)
        assert col == "A" and list(mask) == [1, 0, 1, 0]
        assert prior == ("West" if done else None)
    search = source.createSearchDescriptor.return_value
    search.setSearchString.assert_called_once_with("West")
    assert search.SearchFiltered is True and search.SearchWords is True
    assert search.SearchWildcard is False and search.SearchRegularExpression is False
    source.findAll.assert_called_once_with(search)


@pytest.mark.parametrize("visible", ["T.A3,T.A5", "T.A3", "T.A2,T.A5"])
def test_verify_old_filter_against_every_visible_row_before_replacing(visible):
    tab = Mock()
    tab.createCursor.return_value.getRangeAddress.return_value = SimpleNamespace(
        Sheet=0, EndRow=4, EndColumn=0
    )
    source = ranges(visible)
    source.findAll.side_effect = [
        ranges(text).queryVisibleCells() for text in ("T.A2,T.A4", "T.A3,T.A5")
    ]
    header = Mock()
    header.getDataArray.return_value = (("Team",),)
    tab.getCellRangeByPosition.side_effect = [header, source]
    model = active_filter("East")[0]
    if visible == "T.A3,T.A5":
        _, _, mask, prior = _scan(tab, "Team", "West", lambda: None, model)
        assert list(mask) == [1, 0, 1, 0] and prior == "East"
    else:
        with pytest.raises(Refused, match="hidden"):
            _scan(tab, "Team", "West", lambda: None, model)
    assert source.findAll.call_count == 2


@pytest.mark.parametrize(
    "change", ["window", "sheet", "header", "value", "rows", "cleared", "none"]
)
def test_followup_requires_same_live_filter_view(change):
    info = SimpleNamespace(pid=1, hwnd=12, title="Cases.xlsx")
    state = _filter_state(info, "Open", "A", "Team", "East", bytearray([0, 1, 0, 1]))
    if change == "window":
        info.hwnd = 13
    tab = Mock()
    tab.getName.return_value = "Closed" if change == "sheet" else "Open"
    tab.createCursor.return_value.getRangeAddress.return_value = SimpleNamespace(
        Sheet=0, EndRow=4, EndColumn=0
    )
    field = "Region" if change == "header" else "Team"
    header = Mock()
    header.getDataArray.return_value = ((field,),)
    shown = {"cleared": "T.A2:A5", "rows": "T.A2,T.A5"}.get(change, "T.A3,T.A5")
    source = ranges(shown)
    source.findAll.side_effect = [
        ranges(text).queryVisibleCells() for text in ("T.A2,T.A4", "T.A3,T.A5")
    ]
    tab.getCellRangeByPosition.side_effect = [header, source]
    model = active_filter("North" if change == "value" else "East")[0]

    def scan():
        return _scan(
            tab, field, "West", lambda: None, model, info=info, prior_state=state
        )

    if change == "none":
        assert scan()[3] == "East"
    else:
        with pytest.raises(Refused, match="view changed"):
            scan()
        source.findAll.assert_not_called()


def row(kind, name, y, **extra):
    item = Identity(name=name, control_type=kind, rect=(20, y, 180, y + 16))
    return item, {"offscreen": False, "enabled": True, **extra}, None


@pytest.mark.parametrize(
    "case", ["ok", "substring", "duplicate", "stale", "unchecked", "mixed", "locked"]
)
def test_popup_requires_one_exact_checked_value(case):
    rows = [
        row(50007, "Filter by Condition", 10),
        row(50004, "West", 50, focused=case != "stale", value="West"),
        row(50002, "All", 80, toggle=2 if case == "mixed" else 1),
        row(50002, "Lock", 80, toggle=int(case == "locked")),
        row(50002, "West", 120, toggle=int(case != "unchecked")),
        row(50000, "OK", 220),
        row(50000, "Cancel", 220),
        row(50002, "Unrelated", 700, toggle=0),
    ]
    if case == "substring":
        rows.append(row(50002, "Westside", 140, toggle=1))
    if case == "duplicate":
        rows.append(row(50000, "OK", 220))
    if case == "ok":
        assert _popup(rows, "West") == ((100, 58), (100, 228))
    else:
        with pytest.raises(Refused):
            _popup(rows, "West")
        if case == "mixed":
            assert _popup(rows, "West", replacing=True) == ((100, 58), (100, 228))
        else:
            with pytest.raises(Refused):
                _popup(rows, "West", replacing=True)


@pytest.mark.parametrize(
    "label", ["United Kingdom", "North West", " ", "Bad  spacing", "A\nB", "A" * 32]
)
def test_filter_navigation_preserves_exact_label(monkeypatch, label):
    from gaia.computer.providers.windows import calc_filter, spreadsheet

    provider = Mock()
    info = provider._target_now.return_value
    info.class_name = "SALFRAME"
    info.title = "Cases.xlsx - LibreOffice Calc"
    apply_filter = Mock()
    monkeypatch.setattr(calc_filter, "filter_rows", apply_filter)
    args = (provider, "scalc", "", "Region", "Cases.xlsx", label, "filter_rows")
    if label in ("United Kingdom", "North West"):
        spreadsheet.navigate(*args)
        apply_filter.assert_called_once_with(
            provider, info, "Region", label, prior_state=None
        )
    else:
        with pytest.raises(Refused, match="exact text value"):
            spreadsheet.navigate(*args)
        provider.focus_window.assert_not_called()
        apply_filter.assert_not_called()
