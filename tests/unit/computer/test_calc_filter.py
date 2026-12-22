# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gaia.computer.errors import Refused
from gaia.computer.providers.windows.calc_filter import _popup, _row_mask, _scan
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


@pytest.mark.parametrize(
    "shown,done",
    [("T.A2:A5", False), ("T.A2,T.A4", True), ("T.A3,T.A5", None)],
)
def test_filter_verifies_indices_not_just_count(shown, done):
    tab = Mock()
    tab.createCursor.return_value.getRangeAddress.return_value = SimpleNamespace(
        EndRow=4, EndColumn=0
    )
    source = ranges(shown)
    source.findAll.return_value = ranges("T.A2,T.A4").queryVisibleCells()
    header = Mock()
    header.getDataArray.return_value = (("Team",),)
    tab.getCellRangeByPosition.side_effect = [header, source, source]
    if done is None:
        with pytest.raises(Refused, match="hidden"):
            _scan(tab, "Team", "West", lambda: None)
    else:
        _, col, mask, filtered = _scan(tab, "team", "West", lambda: None)
        assert col == "A" and list(mask) == [1, 0, 1, 0] and filtered is done
    search = source.createSearchDescriptor.return_value
    search.setSearchString.assert_called_once_with("West")
    assert search.SearchFiltered is True and search.SearchWords is True
    assert search.SearchWildcard is False and search.SearchRegularExpression is False
    source.findAll.assert_called_once_with(search)


def row(kind, name, y, **extra):
    item = Identity(name=name, control_type=kind, rect=(20, y, 180, y + 16))
    return item, {"offscreen": False, "enabled": True, **extra}, None


@pytest.mark.parametrize("case", ["ok", "substring", "duplicate", "stale", "unchecked"])
def test_popup_requires_one_exact_checked_value(case):
    rows = [
        row(50007, "Filter by Condition", 10),
        row(50004, "West", 50, focused=case != "stale", value="West"),
        row(50002, "All", 80, toggle=1),
        row(50002, "Lock", 80, toggle=0),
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
