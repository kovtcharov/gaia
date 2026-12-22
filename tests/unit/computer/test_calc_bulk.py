# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check bounded live Calc reads without any desktop or file access."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gaia.computer.errors import ComputerError, Refused
from gaia.computer.providers.windows import calc_bulk as bulk
from gaia.computer.providers.windows import sheet_summary as summary


def frame(handle):
    window = Mock()
    window.getWindowHandle.return_value = handle
    item = Mock()
    item.getContainerWindow.return_value = window
    return item


@pytest.mark.parametrize("handles", [[5], [6, 6], [5, 6], [-1]])
def test_frame_requires_exact_unique_handle(handles):
    from decimal import Decimal

    desktop = Mock()
    frames = desktop.getFrames.return_value
    frames.getCount.return_value = len(handles)
    items = [frame(Decimal(h)) for h in handles]
    frames.getByIndex.side_effect = items.__getitem__
    if handles == [-1]:
        assert bulk._frame(desktop, 0xFFFFFFFF) is items[0]
    elif handles == [5, 6]:
        assert bulk._frame(desktop, 6) is items[1]
    else:
        with pytest.raises(Refused):
            bulk._frame(desktop, 6)


@pytest.mark.parametrize(
    "case",
    [
        "complete",
        "short",
        "wide",
        "number",
        "missing",
        "wrong_header",
        "resized",
        "interrupt",
        "absent",
    ],
)
def test_bulk_only_reads_bound_columns(monkeypatch, case):
    tab = Mock()
    last = 16385
    monkeypatch.setattr(
        bulk, "_last_row", Mock(side_effect=[last, last, last + (case == "resized")])
    )
    seen = []

    def block(col, start, right, end):
        assert col == right and col in (0, 26)
        assert 0 <= start <= end <= last and end - start < 16384
        seen.append((col, start, end))
        if start == 0:
            title = "Phase" if col == 26 else "Team"
            data = [(title if case != "wrong_header" else "Other",)]
        elif col == 26:
            data = [("active",)] * (end - start + 1)
            if case == "number":
                data[0] = (42.0,)
            if case != "absent":
                data[-1] = ("Active",)
        else:
            data = [("North",)] * (end - start + 1)
            if case == "missing":
                data[-1] = (None,)
            if case == "short":
                data.pop()
            if case == "wide":
                data.append(("extra", "data"))
        return SimpleNamespace(getDataArray=lambda: data)

    tab.getCellRangeByPosition.side_effect = block

    def guard():
        if case == "interrupt" and len(seen) == 3:
            raise Refused("interrupted")

    args = (tab, {"AA": "Phase", "A": "Team"}, "Active", guard)
    if case != "complete":
        with pytest.raises(ComputerError):
            bulk._read(*args)
        if case == "interrupt":
            assert len(seen) == 3
        return
    assert bulk._read(*args) == {"North": 2}
    assert seen[-4:] == [(26, last, last), (0, last, last), (26, 0, 0), (0, 0, 0)]


def test_broad_search_counts_the_whole_column(monkeypatch):
    columns = {"C": "Status", "B": "Team"}
    monkeypatch.setattr(
        summary, "_matching_fields", Mock(return_value=(columns, "C", None, "Calls"))
    )
    read = Mock(return_value={"West": 32000, "East": 9001})
    monkeypatch.setattr(bulk, "count_groups", read)
    result = summary.most_rows(None, None, "team,status", "Closed")
    read.assert_called_once_with(None, None, "Calls", columns, "Closed")
    assert result == "West leads with 32,000 of 41,001 rows with Status Closed."


@pytest.mark.parametrize(
    "case", ["valid", "wrong_tab", "changed_window", "changed_counts", "lost_focus"]
)
def test_scan_rechecks_desktop_and_editable_counts(case, monkeypatch):
    import sys

    item = frame(11)
    ctrl = item.getController.return_value
    item.getTitle.return_value = "Book"
    ctrl.getModel.return_value.isReadonly.return_value = False
    ctrl.getActiveSheet.return_value.getName.return_value = (
        "Other" if case == "wrong_tab" else "Records"
    )
    if case == "changed_window":
        item.getContainerWindow.return_value.getWindowHandle.side_effect = [11, 12]
    mock_client = Mock()
    monkeypatch.setitem(sys.modules, "comtypes.client", mock_client)
    monkeypatch.setattr(bulk, "_frame", Mock(return_value=item))
    scan = Mock(side_effect=[{"A": 10}, {"A": 12 if case == "changed_counts" else 10}])
    monkeypatch.setattr(bulk, "_read", scan)
    provider = Mock()
    info = SimpleNamespace(hwnd=11, title="Book", app="scalc")
    provider.win.foreground.return_value = 10 if case == "lost_focus" else 11
    provider._target_now.return_value = info
    provider._com.side_effect = lambda f, timeout: f(Mock())
    args = (provider, info, "Records", {"C": "State", "A": "Area"}, "Active")
    if case != "valid":
        with pytest.raises(Refused):
            bulk.count_groups(*args)
        if case in ("wrong_tab", "lost_focus"):
            scan.assert_not_called()
    else:
        assert bulk.count_groups(*args) == {"A": 10}
        assert scan.call_count == 2
