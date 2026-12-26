# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check bounded live Calc reads without any desktop or file access."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gaia.computer.errors import ComputerError, Refused
from gaia.computer.providers.windows import calc_bulk as bulk
from gaia.computer.providers.windows import sheet_summary as summary


@pytest.mark.parametrize("exposed", [False, True])
def test_grouped_query_uses_direct_scan_only_for_bound_window(monkeypatch, exposed):
    provider = Mock()
    provider._com.side_effect = lambda fn: fn(None)
    info = SimpleNamespace(hwnd=42)
    monkeypatch.setattr(summary.sheet, "_jump", Mock(return_value="header"))
    monkeypatch.setattr(summary, "_row", Mock(return_value={"C": "State", "D": "Team"}))
    monkeypatch.setattr(summary, "_calc_table", Mock(return_value="Sheet1"))
    probe = Mock(return_value=exposed)
    monkeypatch.setattr(bulk, "exposes_window", probe)
    find = Mock(return_value=("C", ["7"], "Sheet1"))
    monkeypatch.setattr(summary.sheet, "_find_rows", find)
    result = summary._matching_fields(
        provider, info, ["state", "team"], "Active", bulk=True
    )
    probe.assert_called_once_with(provider, 42)
    assert result[2:] == (None if exposed else ["7"], "Sheet1")
    assert find.call_count == int(not exposed)


def test_bulk_status_normalizes_case_only_for_conversational_queries(monkeypatch):
    monkeypatch.setattr(bulk, "_last_row", lambda _: 4)
    tab = Mock()
    data = [
        ["Status", "In Progress", "IN PROGRESS", "In Progress Later", "in progress"],
        ["Team", "East", "West", "South", "East"],
    ]

    def read(col, start, right, end):
        values = data[col][start : end + 1]
        return SimpleNamespace(getDataArray=lambda: [(v,) for v in values])

    tab.getCellRangeByPosition.side_effect = read
    args = (tab, {"A": "Status", "B": "Team"}, "in progress", Mock())
    assert bulk._read(*args) == {"East": 1}
    assert bulk._read(*args, fold_status=True) == {"East": 2, "West": 1}


@pytest.mark.parametrize("readonly", [False, True])
def test_blank_count_includes_empty_blocks_and_preserves_zero(monkeypatch, readonly):
    tab = Mock()
    monkeypatch.setattr(bulk, "_last_row", lambda _: 65537)

    def read(col, start, right, end):
        assert col == right == 1
        data = {0: "ID", 1: 0, 2: "0", 3: "  ", 65537: "last"}
        return SimpleNamespace(
            getDataArray=lambda: tuple(
                (data.get(i, ""),) for i in range(start, end + 1)
            )
        )

    tab.getCellRangeByPosition.side_effect = read
    assert bulk._read(
        tab, {"B": "ID"}, None, Mock(), metric="blank_count", readonly=readonly
    ) == (65534, 65537)


def test_blank_count_rejects_unreadable_cells(monkeypatch):
    tab = Mock()
    monkeypatch.setattr(bulk, "_last_row", lambda _: 1)
    tab.getCellRangeByPosition.return_value.getDataArray.side_effect = [
        (("ID",),),
        ((None,),),
    ]
    with pytest.raises(ComputerError, match="Unreadable"):
        bulk._read(tab, {"A": "ID"}, None, Mock(), metric="blank_count")


@pytest.mark.parametrize("labels", [{"A": "Other"}, {"A": "Code", "C": "CODE"}])
def test_blank_count_requires_unique_header(monkeypatch, labels):
    monkeypatch.setattr(summary.sheet, "_jump", Mock())
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    provider = Mock()
    with pytest.raises(ComputerError, match="unique"):
        summary.blank_count(provider, Mock(), "code")
    provider._com.assert_not_called()


@pytest.mark.parametrize("bad", [None, "", " ", "a\nb", 123])
def test_grouped_blanks_require_readable_category_only_on_matching_rows(
    monkeypatch, bad
):
    tab = Mock()
    monkeypatch.setattr(bulk, "_last_row", lambda _: 5)
    data = [["Team", bad, "West", "East", "West", bad], ["ID", 0, "", "  ", "", "id"]]

    def read(col, start, right, end):
        return SimpleNamespace(
            getDataArray=lambda: tuple((x,) for x in data[col][start : end + 1])
        )

    tab.getCellRangeByPosition.side_effect = read
    args = (tab, {"B": "ID", "A": "Team"}, None, Mock())
    assert bulk._read(*args, metric="blank_count") == (3, 5, {"West": 2, "East": 1})
    data[1][1] = ""
    with pytest.raises(ComputerError, match="group label"):
        bulk._read(*args, metric="blank_count")


def test_grouped_blank_count_verifies_headings_and_reports_truncation(monkeypatch):
    provider = Mock()
    info = Mock()
    monkeypatch.setattr(summary.sheet, "_jump", Mock())
    monkeypatch.setattr(summary, "_row", Mock(return_value={"B": "ID", "A": "Team"}))
    monkeypatch.setattr(bulk, "exposes_window", Mock(return_value=True))
    scan = Mock(return_value=(3, 8, {"West": 2, "East": 1}))
    monkeypatch.setattr(bulk, "scan_columns", scan)
    result = summary.blank_count(provider, info, "id,team")
    assert "Blank ID by Team (3 of 8 rows). West (2), East (1)." in result
    assert list(scan.call_args.args[3]) == ["B", "A"]
    scan.return_value = (0, 8, {})
    assert "No blanks found" in summary.blank_count(provider, info, "ID,Team")
    scan.return_value = (100, 100, {f"Team{i}": 1 for i in range(100)})
    result = summary.blank_count(provider, info, "ID,Team")
    assert len(result) <= 400 and "more groups with blanks" in result
    with pytest.raises(ComputerError, match="unique grouping column"):
        summary.blank_count(provider, info, "ID,id")
    with pytest.raises(ComputerError, match="unique grouping column"):
        summary.blank_count(provider, info, "ID,Department")
    with pytest.raises(ComputerError, match="unique column"):
        summary.blank_count(provider, info, "Unknown,Team")


@pytest.fixture
def separate_profile(monkeypatch):
    info = SimpleNamespace(
        hwnd=42, app="scalc", title="Audit.xlsx (read-only) — LibreOffice Calc"
    )
    provider = Mock()
    provider._com.side_effect = lambda fn: fn(None)
    provider.win.foreground.return_value = info.hwnd
    provider._target_now.return_value = info
    provider.input_guard.sample.return_value = (1, 0)
    monkeypatch.setattr(summary.time, "sleep", Mock())
    monkeypatch.setattr(summary.sheet, "_jump", Mock())
    monkeypatch.setattr(summary.sheet, "_calc_shortcut", Mock())
    monkeypatch.setattr(
        summary.sheet, "_address", Mock(return_value=(SimpleNamespace(name="D5"), None))
    )
    monkeypatch.setattr(summary, "_calc_table", Mock(return_value="Sheet1"))
    monkeypatch.setattr(summary, "_row", Mock(return_value={"B": "ID", "D": "Team"}))
    monkeypatch.setattr(bulk, "exposes_window", Mock(return_value=False))
    monkeypatch.setattr(
        bulk, "scan_columns", Mock(side_effect=AssertionError("Wrong profile"))
    )
    cells = [
        {"B": "ID", "D": "Team"},
        {"B": None, "D": "East"},
        {"B": "0", "D": "West"},
        {"B": 0, "D": "North"},
        {"B": " ", "D": "East"},
    ]
    monkeypatch.setattr(summary, "_table_rows", Mock(return_value=cells))
    return provider, info


def test_separate_profile_counts_every_row_from_verified_window(separate_profile):
    result = summary.blank_count(*separate_profile, "id,team")
    assert "2 of 4 rows" in result and "East (2)" in result
    assert summary._table_rows.call_args.args[3] == ["1", "2", "3", "4", "5"]
    assert summary._table_rows.call_args.args[5] == "Sheet1"
    assert summary.sheet._calc_shortcut.call_args.args[3] == 0x23
    assert summary.sheet._jump.call_count == 2


@pytest.mark.parametrize("end", ["A1", "B1", "B3:D5", "D514", "D1048576"])
def test_separate_profile_rejects_unverified_or_oversized_range(separate_profile, end):
    summary.sheet._address.return_value = (SimpleNamespace(name=end), None)
    with pytest.raises(ComputerError):
        summary.blank_count(*separate_profile, "ID")
    summary._table_rows.assert_not_called()


def test_separate_profile_rejects_changed_or_partial_results(separate_profile):
    provider, info = separate_profile
    info.title = "Audit.xlsx — LibreOffice Calc"
    cells = summary._table_rows.return_value
    summary._table_rows.side_effect = [cells, cells[:-1] + [{"B": "filled"}]]
    with pytest.raises(Refused, match="changed"):
        summary.blank_count(provider, info, "ID")
    summary._table_rows.side_effect = [cells[:-1]]
    with pytest.raises(ComputerError, match="Incomplete"):
        summary.blank_count(provider, info, "ID")


def test_separate_profile_stops_when_user_changes_window(separate_profile):
    provider, info = separate_profile
    provider.win.foreground.return_value = 55
    with pytest.raises(Refused, match="focus"):
        summary.blank_count(provider, info, "ID")
    summary._table_rows.assert_not_called()


def sparse_tab(addresses, count, cells):
    tab = Mock()
    tab.getName.return_value = "Work"
    ranges = tab.getCellRangeByPosition.return_value.queryContentCells.return_value
    ranges.getRangeAddressesAsString.return_value = addresses
    ranges.getCount.return_value = count
    ranges.computeFunction.return_value = cells
    return tab


@pytest.mark.parametrize(
    "addresses,count,cells",
    [
        ("Work.A2", 2, 1),
        ("Work.A2", 1, 2),
        ("Work.A1", 1, 1),
        ("Work.B2", 1, 1),
        ("Work.A101", 1, 1),
        ("Work.A2:A8,Work.A8", 2, 8),
        ("Work.A5:A3", 1, 3),
        ("Work.A2,Other.A3", 2, 2),
    ],
)
def test_sparse_prefix_rejects_incomplete_or_wrong_ranges(addresses, count, cells):
    with pytest.raises(ComputerError):
        bulk._prefix_blocks(sparse_tab(addresses, count, cells), "A", 0, 99)


def test_sparse_prefix_bounds_reads_and_includes_formulas():
    tab = sparse_tab("Work.AA2,Work.AA9:AA20009,Work.AA100001", 3, 20003)
    assert bulk._prefix_blocks(tab, "AA", 26, 100000) == [
        (1, 16384),
        (16385, 20008),
        (100000, 100000),
    ]
    tab.getCellRangeByPosition.assert_called_once_with(26, 1, 26, 100000)
    tab.getCellRangeByPosition.return_value.queryContentCells.assert_called_once_with(
        20
    )


@pytest.mark.parametrize("count,cells", [(0, 0), (1, 50000), (4097, 5000)])
def test_dense_or_fragmented_prefix_uses_bounded_full_reads(count, cells):
    tab = sparse_tab("", count, cells)
    assert list(bulk._prefix_blocks(tab, "A", 0, 65537)) == list(bulk._blocks(65537))


def test_sparse_and_dense_rankings_match_across_gaps(monkeypatch):
    monkeypatch.setattr(bulk, "_last_row", lambda _: 65536)
    tab = sparse_tab("Work.A2,Work.A30001,Work.A65537", 3, 3)
    lookup = tab.getCellRangeByPosition.return_value
    winners = {1: ("C1", -2), 30000: ("C2", -9), 65536: ("C3", -9)}
    actual = []

    def block(col, start, right, end):
        if end == 65536 and start == 1:
            return lookup
        if start == 0:
            values = [("InvoiceNo" if col == 0 else "Quantity",)]
        else:
            actual.append((start, end))
            values = [(winners.get(i, (55, -999))[col],) for i in range(start, end + 1)]
        return SimpleNamespace(getDataArray=lambda: values)

    tab.getCellRangeByPosition.side_effect = block
    args = (tab, {"A": "InvoiceNo", "B": "Quantity"}, "C", Mock())
    full = bulk._read(*args, metric="cancellation")
    assert full[:-1] == (-9, 30001, "C2", 2, (65537, "C3"))
    actual.clear()
    assert bulk._read(*args, metric="cancellation", readonly=True) == full
    assert sum(end - start + 1 for start, end in actual) == 6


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
    if handles == [5]:
        assert bulk._frame(desktop, 6, probe=True) is None
    if handles == [6, 6]:
        with pytest.raises(Refused):
            bulk._frame(desktop, 6, probe=True)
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
    monkeypatch.setattr(bulk, "scan_columns", read)
    result = summary.most_rows(None, None, "team,status", "Closed")
    read.assert_called_once_with(
        None, None, "Calls", columns, "Closed", fold_status=False
    )
    assert result == "West leads with 32,000 of 41,001 rows with Status Closed."


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "wrong_tab",
        "changed_window",
        "changed_counts",
        "lost_focus",
        "unlocked",
        "interrupted",
    ],
)
def test_scan_rechecks_desktop_and_editable_counts(case, monkeypatch):
    import sys

    item = frame(11)
    ctrl = item.getController.return_value
    item.getTitle.return_value = "Book"
    ctrl.getModel.return_value.isReadonly.return_value = False
    if case == "unlocked":
        ctrl.getModel.return_value.isReadonly.side_effect = [True, False]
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
    if case == "interrupted":
        ctrl.getModel.return_value.isReadonly.return_value = True
        provider.input_guard.watch.return_value.side_effect = [
            None,
            None,
            None,
            None,
            Refused("interrupted"),
        ]

        def read(tab, columns, key, check, **kwargs):
            assert kwargs["readonly"]
            check()
            check()
            pytest.fail("input ignored")

        scan.side_effect = read
    args = (provider, info, "Records", {"C": "State", "A": "Area"}, "Active")
    if case != "valid":
        with pytest.raises(Refused):
            bulk.scan_columns(*args)
        if case in ("wrong_tab", "lost_focus"):
            scan.assert_not_called()
    else:
        assert bulk.scan_columns(*args) == {"A": 10}
        assert scan.call_count == 2


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("cancellation", (-14, 4, "C49", 2, (5, "C30"))),
        ("prefix_min", (-14, 4, "C49", 2, (5, "C30"))),
        ("prefix_max", (-1, 3, "C41", 1, None)),
    ],
)
def test_prefix_scan_filters_before_ranking(metric, expected, monkeypatch):
    data = [
        ["Number", 352.0, "C41", "C49", "C30", "XC", "c49"],
        ["Score", -880, -1, -14, -14, 99, -100],
    ]
    tab = Mock()

    def block(col, start, right, end):
        assert col == right
        return Mock(getDataArray=lambda: [(x,) for x in data[col][start : end + 1]])

    tab.getCellRangeByPosition.side_effect = block
    monkeypatch.setattr(bulk, "_last_row", lambda tab: 6)
    args = (tab, {"A": "Number", "B": "Score"}, "C", Mock())
    assert bulk._read(*args, metric=metric)[:-1] == expected
    if metric == "cancellation":
        data.append(["Country", "DE", "FR", "FR", " de ", "", "DE"])
        cols = {**args[1], "C": "Country"}
        assert bulk._read(tab, cols, "C:DE", Mock(), metric=metric)[:-1] == (
            -14,
            5,
            "C30",
            1,
            None,
        )
        assert bulk._read(tab, cols, "C:IT", Mock(), metric=metric) is None
        with pytest.raises(ComputerError, match="filters"):
            bulk._read(tab, args[1], "C:DE", Mock(), metric=metric)
        data[-1][-1] = None
        with pytest.raises(ComputerError, match="Country"):
            bulk._read(tab, cols, "C:DE", Mock(), metric=metric)
    for invalid in ("", None, True, 1.5, 2**53, float("nan"), float("inf")):
        data[1][2] = invalid
        with pytest.raises(ComputerError):
            bulk._read(*args, metric=metric)
    data[1][2] = -1
    data[0][2] = "Customer"
    with pytest.raises(ComputerError):
        bulk._read(*args, metric="cancellation")
    assert bulk._read(tab, args[1], "ZZ", Mock(), metric=metric) is None


@pytest.mark.parametrize(
    "case", ["valid", "stale", "renamed", "duplicate", "nonnegative", "empty"]
)
def test_prefix_rechecks_selected_row(monkeypatch, case):
    provider = Mock()
    provider._com.side_effect = lambda f: f(Mock())
    labels = {"A": "Quantity", "B": "Description", "C": "InvoiceNo"}
    if case == "duplicate":
        labels["D"] = "quantity"
    monkeypatch.setattr(summary.sheet, "_jump", Mock())
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    monkeypatch.setattr(summary, "_calc_table", Mock(return_value="Active"))
    value = 1 if case == "nonnegative" else -45
    scan = Mock(return_value=(value, 89, "C20", 2, (93, "C21"), "digest"))
    monkeypatch.setattr(bulk, "scan_columns", scan)
    record = {
        "A": str(value) if case != "stale" else "-9",
        "B": "Item",
        "C": "C20" if case != "renamed" else "C21",
    }
    monkeypatch.setattr(summary, "_table_rows", Mock(return_value=[record]))
    info = SimpleNamespace(pid=8, hwnd=13, title="Work.xlsx")
    args = (provider, info, "cancellation", "Quantity,InvoiceNo", "C")
    if case == "valid":
        labels["E"] = "Country"
        record["E"] = "France"
        filtered = (*args[:-1], "C:France")
        assert "for France" in summary.prefix_extreme(*filtered)["observation"]
        record["E"] = "Spain"
        with pytest.raises(Refused, match="country"):
            summary.prefix_extreme(*filtered)
    if case == "empty":
        scan.return_value = None
        assert (
            summary.prefix_extreme(*args)
            == "No rows in the active sheet have InvoiceNo starting with “C”."
        )
        summary._table_rows.assert_not_called()
    elif case in ("valid", "nonnegative"):
        result = summary.prefix_extreme(*args)
        if case == "valid":
            assert (
                "45 units" in result["observation"]
                and "C20" in result["observation"]
                and "2 tied rows" in result["observation"]
            )
            token = result["tie_id"]
            record["C"] = "C21"
            other = summary.prefix_extreme(*args, tie_id=token)
            assert other["selected_tie"] == token
            assert "row 93, C21" in other["observation"]
            scan.return_value = (value, 89, "C20", 5, (93, "C21"), "digest")
            with pytest.raises(Refused, match="tied rows changed"):
                summary.prefix_extreme(*args, tie_id=token)
            record["C"] = "C20"
            record["B"] = "Item  "
            first = summary.prefix_extreme(*args)
            assert "Item. Showing the first of 5" in first["observation"]
            record["C"] = "C21"
            next_row = summary.prefix_extreme(*args, tie_id=first["tie_id"])
            assert "row 93, C21" in next_row["observation"]
            assert (
                next_row["observation"]
                == "Match 2 of 5 · row 93, C21 · 45 units. Item."
            )
            for rank in (3, 4, 5, 6):
                scan.return_value = (
                    value,
                    89,
                    "C20",
                    5,
                    (90 + min(rank, 5), "C21"),
                    "digest",
                )
                next_row = summary.prefix_extreme(*args, tie_id=next_row["tie_id"])
                assert scan.call_args.kwargs["tie_rank"] == rank
                if rank <= 5:
                    assert f"Match {rank} of 5" in next_row["observation"]
                else:
                    assert "last of 5" in next_row["observation"]
                    assert "tie_id" not in next_row
            before = summary._table_rows.call_count
            for changed in [
                None,
                (value, 89, "C20", 1, None, "digest"),
                (value, 89, "C20", 2, (94, "C21"), "changed"),
                (value, 89, "C20", 3, None, "digest"),
            ]:
                scan.return_value = changed
                with pytest.raises(Refused, match="tied rows changed"):
                    summary.prefix_extreme(*args, tie_id=token)
            scan.return_value = (value, 89, "C20", 2, (93, "C21"), "digest")
            info.hwnd += 1
            with pytest.raises(Refused, match="tied rows changed"):
                summary.prefix_extreme(*args, tie_id=token)
            assert summary._table_rows.call_count == before
        else:
            assert "couldn't verify" in result
    else:
        with pytest.raises((ComputerError, Refused)):
            summary.prefix_extreme(*args)


def test_tie_across_blocks_is_reset_by_a_better_result(monkeypatch):
    tab = Mock()
    codes = ["Code"] + ["A"] * 16383 + ["A1", "A2"]
    scores = ["Score"] + [0] * 16383 + [2, 2]

    def block(col, start, right, end):
        assert col == right and end - start < 16384
        values = (codes, scores)[col]
        return Mock(getDataArray=lambda: [(x,) for x in values[start : end + 1]])

    tab.getCellRangeByPosition.side_effect = block
    monkeypatch.setattr(bulk, "_last_row", lambda tab: len(codes) - 1)
    args = (tab, {"A": "Code", "B": "Score"}, "A", Mock())
    assert bulk._read(*args, metric="prefix_max")[:-1] == (
        2,
        16385,
        "A1",
        2,
        (16386, "A2"),
    )
    for code, score, expected in [
        ("A3", 2, (2, 16385, "A1", 3, (16386, "A2"))),
        ("A4", 3, (3, 16388, "A4", 1, None)),
        ("A5", 3, (3, 16388, "A4", 2, (16389, "A5"))),
    ]:
        codes.append(code)
        scores.append(score)
        assert bulk._read(*args, metric="prefix_max")[:-1] == expected


def test_country_skips_unrelated_blocks_without_skipping_validation(monkeypatch):
    data = [
        ["InvoiceNo", "C1", "C2", "C3", "C4", "C5"],
        ["Quantity", -900, -200, -11, -77, -11],
        ["Country", "UK", "ES", " pt ", "ES", "Pt"],
    ]
    tab = Mock()
    reads = []

    def block(col, start, right, end):
        if start:
            reads.append((col, start))
        return Mock(getDataArray=lambda: [(x,) for x in data[col][start : end + 1]])

    tab.getCellRangeByPosition.side_effect = block
    monkeypatch.setattr(bulk, "_last_row", lambda tab: 5)
    monkeypatch.setattr(bulk, "_blocks", lambda last: [(1, 2), (3, 4), (5, 5)])
    cols = {"A": "InvoiceNo", "B": "Quantity", "C": "Country"}
    result = bulk._read(tab, cols, "C:PT", Mock(), metric="cancellation")
    assert result[:-1] == (-11, 4, "C3", 2, (6, "C5"))
    assert reads == [(2, 1), (2, 3), (0, 3), (1, 3), (2, 5), (0, 5), (1, 5)]
    reads.clear()
    assert bulk._read(tab, cols, "C:FR", Mock(), metric="cancellation") is None
    assert reads == [(2, 1), (2, 3), (2, 5)]
    for i in (1, 4):
        data[2][i] = None
        with pytest.raises(ComputerError, match="Country"):
            bulk._read(tab, cols, "C:PT", Mock(), metric="cancellation")
        data[2][i] = "ES"


def test_tie_rank_preserves_order_and_detects_changed_later_match(monkeypatch):
    codes = ["Code", "A1", "A2", "A3", "A4", "A5"]
    scores = ["Score", 8, 8, 8, 8, 8]
    tab = Mock()
    tab.getCellRangeByPosition.side_effect = lambda col, start, right, end: Mock(
        getDataArray=lambda: [(x,) for x in (codes, scores)[col][start : end + 1]]
    )
    monkeypatch.setattr(bulk, "_last_row", lambda tab: len(codes) - 1)
    args = (tab, {"A": "Code", "B": "Score"}, "A", Mock())
    first = bulk._read(*args, metric="prefix_max", tie_rank=1)
    for rank in (2, 3, 4, 5, 6):
        result = bulk._read(*args, metric="prefix_max", tie_rank=rank)
        assert result[-1] == first[-1]
        assert result[4] == (min(rank, 5) + 1, f"A{min(rank, 5)}")
    codes[-1] = "A9"
    assert bulk._read(*args, metric="prefix_max", tie_rank=2)[-1] != first[-1]


def test_cancelled_units_sum_every_line_and_reject_bad_quantities(monkeypatch):
    data = [
        ["InvoiceNo", "C1", "C2", "C1", "C3", 22],
        ["Quantity", -5, -6, -7, -200, 11],
        ["Country", "West", "WEST", " west ", "East", "West"],
    ]
    tab = Mock()

    def block(col, start, right, end):
        return Mock(getDataArray=lambda: [(x,) for x in data[col][start : end + 1]])

    tab.getCellRangeByPosition.side_effect = block
    monkeypatch.setattr(bulk, "_last_row", lambda tab: 5)
    monkeypatch.setattr(bulk, "_blocks", lambda last: [(1, 2), (3, 5)])
    columns = {"A": "InvoiceNo", "B": "Quantity", "C": "Country"}

    def scan():
        return bulk._read(tab, columns, "C:West", Mock(), metric="cancelled_units")

    assert scan() == ({"C1": 2, "C2": 1}, 18)
    for value in (1, 0.5, None, "-7", True):
        data[1][3] = value
        with pytest.raises(ComputerError, match="quantity|whole number"):
            scan()
    data[0][3] = "Credit"
    with pytest.raises(ComputerError, match="numbering"):
        scan()


def test_invoice_follow_up_rechecks_identity_and_line_counts(monkeypatch):
    info = SimpleNamespace(pid=2, hwnd=42, title="Books.xlsx")
    provider = Mock()
    provider._com.side_effect = lambda fn: fn(None)
    labels = {"A": "InvoiceNo", "B": "Quantity", "C": "Country"}
    monkeypatch.setattr(summary.sheet, "_jump", Mock(return_value="header"))
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    table = Mock(return_value="Sheet1")
    monkeypatch.setattr(summary, "_calc_table", table)
    scan = Mock(return_value=({"C1": 2, "C2": 1}, True))
    monkeypatch.setattr(bulk, "scan_columns", scan)
    prior = summary.prefix_extreme(
        provider, info, "distinct_cancellations", "Country,InvoiceNo", "C:West"
    )
    assert prior["invoice_count"] == 2
    args = (provider, info, "cancelled_units", "Quantity,InvoiceNo", "C:West")
    scan.return_value = ({"C2": 1, "C1": 2}, 18)
    result = summary.prefix_extreme(*args, invoice_set=prior["invoice_set"])
    assert "18 cancelled units across 2 invoices (3 lines)" in result["observation"]
    for tab, counts in [
        ("Sheet2", {"C1": 2, "C2": 1}),
        ("Sheet1", {"C3": 2, "C2": 1}),
        ("Sheet1", {"C1": 1, "C2": 2}),
    ]:
        table.return_value = tab
        scan.return_value = (counts, 18)
        with pytest.raises(Refused, match="invoice set changed"):
            summary.prefix_extreme(*args, invoice_set=prior["invoice_set"])


def test_grouped_distinct_across_blocks_with_ties_and_missing_labels(monkeypatch):
    data = [
        ["ID", "C1", "C2", "C1", "C1", "C3", 42, "C4"],
        ["Region", "West", " west ", "WEST", "East", "South", "", "North"],
    ]
    tab = Mock()

    def block(col, start, right, end):
        return Mock(getDataArray=lambda: [(x,) for x in data[col][start : end + 1]])

    tab.getCellRangeByPosition.side_effect = block
    monkeypatch.setattr(bulk, "_last_row", lambda tab: 7)
    monkeypatch.setattr(bulk, "_blocks", lambda last: [(1, 2), (3, 7)])
    args = (tab, {"A": "ID", "B": "Region"}, "C:2", Mock())
    counts, lines = bulk._read(*args, metric="rank_distinct")
    assert counts == {"West": 2, "East": 1, "South": 1, "North": 1}
    assert lines == 6
    answer = summary._rank_groups(counts, lines, "Region", "ID", "C:2", "rank_distinct")
    assert "West (2), East (1)" in answer
    assert "6 matching rows across 4 groups" in answer
    assert "tied" in answer
    data[1][-1] = " "
    with pytest.raises(ComputerError, match="unreadable group"):
        bulk._read(*args, metric="rank_distinct")
    data[1][-1] = "North"
    data[0][-1] = "Credit"
    with pytest.raises(ComputerError, match="numbering scheme"):
        bulk._read(*args, metric="rank_cancellations")


def test_distinct_prefix_counts_ids_separately_from_matching_lines(monkeypatch):
    data = [
        ["TicketID", "R1", "R1", "R2", "R3", "r4", 42, "R5"],
        ["Region", "West", " west ", "West", "East", "West", "West", ""],
    ]
    tab = Mock()

    def block(col, start, right, end):
        assert col == right
        return Mock(getDataArray=lambda: [(x,) for x in data[col][start : end + 1]])

    tab.getCellRangeByPosition.side_effect = block
    monkeypatch.setattr(bulk, "_last_row", lambda tab: 7)
    cols = {"A": "TicketID", "B": "Region"}
    assert bulk._read(tab, cols, "R:West", Mock(), metric="prefix_distinct") == (
        {"R1": 2, "R2": 1},
        True,
    )
    assert bulk._read(tab, cols, "R:North", Mock(), metric="prefix_distinct") == (
        {},
        False,
    )
    data[1][6] = "North"
    monkeypatch.setattr(bulk, "_prefix_blocks", lambda *args: [(1, 5)])
    monkeypatch.setattr(bulk, "_last_row", lambda tab: 65536)
    # The filter can occur exclusively on rows omitted by a sparse ID scan.
    monkeypatch.setattr(bulk, "_blocks", lambda last: [(1, 7)])
    assert bulk._read(
        tab, cols, "R:North", Mock(), metric="prefix_distinct", readonly=True
    ) == ({}, True)
    data[0][1:4] = ["C1", "C2", "C2"]
    assert bulk._read(tab, cols, "C:West", Mock(), metric="distinct_cancellations") == (
        {"C1": 1, "C2": 2},
        True,
    )
    data[0][2] = "Cancelled"
    with pytest.raises(ComputerError, match="numbering"):
        bulk._read(tab, cols, "C:West", Mock(), metric="distinct_cancellations")
    data[0][3] = "R2"
    data[1][3] = 2
    with pytest.raises(ComputerError, match="text filter"):
        bulk._read(tab, cols, "R:West", Mock(), metric="prefix_distinct")
