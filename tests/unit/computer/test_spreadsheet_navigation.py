# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Spreadsheet navigation must verify the field, not just a typed value."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import ComputerError, Refused
from gaia.computer.providers.windows import sheet_summary as summary
from gaia.computer.providers.windows import spreadsheet as sheet


@pytest.mark.parametrize(
    "value,expected",
    [(None, "blank."), ("", "blank."), ("  ", "blank."), ("00123", "00123")],
)
def test_named_cell_binds_sheet_and_column(monkeypatch, value, expected):
    provider = Mock()
    provider._com.return_value = "Requests"
    labels = {"D": "complaint_type", "E": "Descriptor"}
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    read = Mock(return_value=[{"E": value}])
    monkeypatch.setattr(summary, "_table_rows", read)
    jump = Mock(return_value="selected")
    answer = summary.read_named_cells(
        provider, 1, "header", jump, "92594", ["descriptor"]
    )
    assert answer == f"Descriptor is {expected}"
    jump.assert_called_once_with("A92594")
    read.assert_called_once_with(
        provider, 1, "selected", ["92594"], {"E": "Descriptor"}, "Requests"
    )


@pytest.mark.parametrize(
    "fields",
    [
        "the status, facility_type and agency",
        "status, the facility type, and the agency",
        "Status,facility_type,agency",
    ],
)
def test_literal_list_preserves_order_and_empty_cells(monkeypatch, fields):
    provider = Mock()
    info = SimpleNamespace(
        hwnd=10, class_name="SALFRAME", title="Data.xlsx - LibreOffice Calc"
    )
    provider._target_now.return_value = info
    provider._com.return_value = "Requests"
    frame = (Image.new("RGB", (300, 120)), (0, 0), (1, 2, 3, 4), (5, 6, 7, 8))
    jump = Mock(return_value=frame)
    monkeypatch.setattr(sheet, "_jump", jump)
    labels = {"B": "agency", "D": "complaint_type", "F": "status", "I": "facility_type"}
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    read = Mock(return_value=[{"B": "DHS", "F": "Closed", "I": None}])
    monkeypatch.setattr(summary, "_table_rows", read)
    answer = sheet.navigate(provider, "scalc", "92594", fields, "Data.xlsx")
    assert answer == "status is Closed · facility_type is blank · agency is DHS"
    assert [call.args[2] for call in jump.call_args_list] == ["A1", "A92594"]
    read.assert_called_once_with(
        provider,
        info,
        frame,
        ["92594"],
        {"F": "status", "I": "facility_type", "B": "agency"},
        "Requests",
    )


@pytest.mark.parametrize(
    "heading", ["Request ID", "request_no", "Unique_Key", "RequestNumber", "ID"]
)
def test_spoken_identifier_requires_one_key_heading(heading):
    labels = {"A": "request_date", "B": heading, "C": "customer_id"}
    assert summary._record_identifier(labels, "request") == "B"
    for other in ("request_id", "Unique Key", "ID"):
        with pytest.raises(ComputerError, match="exact identifier"):
            summary._record_identifier({**labels, "D": other}, "request")
    with pytest.raises(ComputerError):
        summary._record_identifier({"A": "request_date", "B": "customer_id"}, "request")


def test_spoken_key_checks_live_tab_and_reads_named_columns(monkeypatch):
    labels = {"A": "unique_key", "B": "complaint_type", "C": "closed_date"}
    monkeypatch.setattr(sheet, "_jump", Mock())
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    monkeypatch.setattr(
        sheet, "_find_rows", Mock(return_value=(None, ["12"], "Requests"))
    )
    values = {"A": "B42", "B": "Noise", "C": "2025-09-01"}
    monkeypatch.setattr(summary, "_table_rows", Mock(return_value=[values]))
    args = (Mock(), 1, "request identifier, complaint and closed_date", "B42")
    assert summary.lookup_fields(*args) == (
        "Row 12 — unique_key B42, complaint_type Noise, closed_date 2025-09-01."
    )
    values["A"] = "C42"
    with pytest.raises(ComputerError, match="identifier"):
        summary.lookup_fields(*args)


def test_keyed_record_spoken_columns_keep_exact_key(monkeypatch):
    labels = {"A": "record_id", "B": "closed_date", "C": "incident_zip"}
    monkeypatch.setattr(sheet, "_jump", Mock())
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    find = Mock(return_value=(None, ["54"], "Sheet"))
    monkeypatch.setattr(sheet, "_find_rows", find)
    names = ["record_id", "closed date", "incident zip"]
    assert summary._matching_fields(Mock(), 1, names, "27", allow_type=True) == (
        labels,
        "A",
        ["54"],
        "Sheet",
    )
    for fields, allow in [
        (["record id", "closed date"], True),
        (["record_id", "incident zip"], False),
        (["record_id", "closed_date", "closed date"], True),
    ]:
        with pytest.raises(ComputerError):
            summary._matching_fields(Mock(), 1, fields, "27", allow_type=allow)
    find.assert_called_once()


def test_literal_name_precedes_spoken_alias():
    labels = {"B": "item_code", "C": "Item Code"}
    assert summary._named_column(labels, "item code") == "C"


def test_duplicate_alias_fails_before_navigation(monkeypatch):
    monkeypatch.setattr(summary, "_row", Mock(return_value={"B": "item_code"}))
    jump = Mock()
    with pytest.raises(Refused, match="distinct"):
        summary.read_named_cells(
            Mock(), 1, "header", jump, "3", ["item_code", "item code"]
        )
    jump.assert_not_called()


@pytest.mark.parametrize("labels", [{"D": "other"}, {"D": "name", "E": "Name"}])
def test_named_cell_rejects_missing_or_ambiguous_heading(monkeypatch, labels):
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    jump = Mock()
    with pytest.raises(ComputerError, match="unique column"):
        summary.read_named_cells(Mock(), 1, "header", jump, "3", ["name"])
    jump.assert_not_called()


@pytest.mark.parametrize(
    "row", ["0", "-2", "001", "1048577", "1:2", "B2", "=1+1", 2, "9\n"]
)
def test_no_untrusted_keys(row):
    provider = Mock()
    with pytest.raises(Refused):
        sheet.navigate(provider, "scalc", row, "", "Data.xlsx")
    provider.focus_window.assert_not_called()


@pytest.mark.parametrize(
    "case", ["behind", "front", "foreign", "duplicate", "changed", "input", "denied"]
)
def test_find_all_activates_only_new_owned_results(monkeypatch, case):
    monkeypatch.setattr(sheet.time, "sleep", lambda _: None)
    provider = Mock()
    info = SimpleNamespace(hwnd=10, pid=3, app="calc")
    provider._target_now.return_value = None if case == "changed" else info
    win = provider.win
    win.top_windows.return_value = [20, 21] if case == "duplicate" else [20]
    win.user32.GetWindow.return_value = 10
    win.class_name.return_value = "SALSUBFRAME"
    provider._window_info.return_value.title = "Search Results"
    win.foreground.return_value = {"front": 20, "foreign": 30}.get(case, 10)
    if case == "input":
        provider.input_guard.check_since.side_effect = Refused("input")

    def focus(hwnd, check, *, native_only):
        assert hwnd == 20 and native_only
        check()
        if case == "denied":
            return False
        win.foreground.return_value = hwnd
        return True

    provider.focus_window.side_effect = focus
    if case in ("behind", "front"):
        assert sheet._await_results(provider, info, 123) == 20
    else:
        with pytest.raises(Refused):
            sheet._await_results(provider, info, 123)
    assert provider.focus_window.call_count == int(case in ("behind", "denied"))
    provider.input_guard.check_since.assert_called_with(123)


def test_find_all_waits_for_focused_dialog_to_become_visible(monkeypatch):
    monkeypatch.setattr(sheet.time, "sleep", lambda _: None)
    provider = Mock()
    info = SimpleNamespace(hwnd=10, pid=3, app="calc")
    provider._target_now.return_value = info
    win = provider.win
    win.foreground.return_value = 20
    win.user32.GetWindow.return_value = 10
    win.pid.return_value = 3
    win.class_name.return_value = "SALSUBFRAME"
    win.top_windows.side_effect = [[], [20]]
    provider._window_info.return_value.title = "Search Results"
    assert sheet._await_results(provider, info, 123) == 20
    provider.focus_window.assert_not_called()
    assert win.top_windows.call_count == 2


def test_find_all_accepts_focus_transfer_during_enumeration(monkeypatch):
    monkeypatch.setattr(sheet.time, "sleep", lambda _: None)
    monkeypatch.setattr(sheet, "_dialogs", Mock(return_value=[20]))
    provider = Mock()
    info = SimpleNamespace(hwnd=10, pid=3, app="calc")
    provider._target_now.return_value = info
    provider.win.foreground.side_effect = [10, 20, 20]
    assert sheet._await_results(provider, info, 123) == 20
    provider.focus_window.assert_not_called()


def test_find_ready_probes_immediately_and_waits_only_for_missing_state(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(sheet.time, "sleep", sleep)
    initial = (SimpleNamespace(name="old"), Mock())
    ready = (SimpleNamespace(name="new"), Mock())
    assert sheet._ready_find(lambda: initial) == initial
    sleep.assert_not_called()
    read = Mock(side_effect=[None, initial, ready])
    assert sheet._ready_find(read, "new") == ready
    assert sleep.call_count == 2


def test_find_ready_does_not_retry_interrupts_or_accept_stale_text(monkeypatch):
    monkeypatch.setattr(sheet.time, "sleep", lambda _: None)
    stale = (SimpleNamespace(name="old"), Mock())
    with pytest.raises(Refused, match="search text"):
        sheet._ready_find(lambda: stale, "new")
    read = Mock(side_effect=[None, Refused("lost focus"), stale])
    with pytest.raises(Refused, match="lost focus"):
        sheet._ready_find(read)
    assert read.call_count == 2


def test_repeated_find_rechecks_after_pointer_moves(monkeypatch):
    provider = Mock()
    info = SimpleNamespace(hwnd=10, app="calc")
    provider.input_guard.checkpoint.return_value = (1, Mock())
    provider.input_guard.sample.return_value = (2, None)
    provider.win.foreground.return_value = info.hwnd
    provider._target_now.return_value = info
    monkeypatch.setattr(sheet, "_dialogs", Mock(return_value=[]))
    monkeypatch.setattr(sheet, "_open_find", Mock())
    button = Mock(control_type=50000)
    button.centre.return_value = (50, 80)
    provider._com.side_effect = [(SimpleNamespace(name="match"), button), None]
    with pytest.raises(Refused, match="search changed"):
        sheet._find_rows(provider, info, "match")
    provider._pointer.show.assert_called_once()
    provider.win.type_query.assert_not_called()
    provider.win.click.assert_not_called()
    assert provider._com.call_count == 2


def test_find_all_never_reuses_a_preexisting_dialog(monkeypatch):
    provider = Mock()
    provider.input_guard.checkpoint.return_value = (1, Mock())
    monkeypatch.setattr(sheet, "_dialogs", Mock(return_value=[20]))
    with pytest.raises(Refused, match="Close existing"):
        sheet._find_rows(provider, SimpleNamespace(hwnd=10), "test")
    provider.focus_window.assert_not_called()


@pytest.mark.parametrize(
    "key", ["In Progress", "Leading ", " two", "x" * 33, "=1+2", "A\nB", "A|B"]
)
def test_grouped_filter_accepts_only_bounded_literal_text(monkeypatch, key):
    provider = Mock()
    provider._target_now.return_value = SimpleNamespace(
        hwnd=10, class_name="SALFRAME", title="Data.xlsx - LibreOffice Calc"
    )
    count = Mock(return_value="verified")
    monkeypatch.setattr(summary, "most_rows", count)
    args = (provider, "scalc", "", "team,state", "Data.xlsx", key)
    if key == "In Progress":
        assert sheet.navigate(*args, "most_rows") == "verified"
        count.assert_called_once_with(
            provider, provider._target_now.return_value, "team,state", key
        )
        with pytest.raises(Refused):
            sheet.navigate(*args, "sum")
    else:
        with pytest.raises(Refused):
            sheet.navigate(*args, "most_rows")
        provider.focus_window.assert_not_called()


def test_plain_status_requires_whole_cell_and_preserves_literal_identifiers():
    cells = ["Data", "$B$2", "Open", "Data", "$B$3", "Reopened", "Data", "$B$4", "OPEN"]
    args = (cells, ["3 results found"], "open")
    assert sheet._matches(*args, target_column="B", fold_status=True) == (
        "B",
        ["2", "4"],
    )
    with pytest.raises(ComputerError, match="exact value"):
        sheet._matches(*args, target_column="B")


def test_substring_match_never_moves_focus():
    provider = Mock()
    provider._target_now.return_value = SimpleNamespace(
        class_name="SALFRAME", title="Old Data.xlsx - LibreOffice Calc"
    )
    with pytest.raises(Refused):
        sheet.navigate(provider, "scalc", "2", "", "Data.xlsx")
    provider.focus_window.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "duplicate",
        "ambiguous",
        "changed",
        "blank",
        "empty",
        "multiline",
        "missing",
        "short",
        "multiple",
        "short-key",
    ],
)
def test_named_fields_follow_verified_key(monkeypatch, case):
    labels = {"A": "Status", "B": "Case_ID", "C": "Team"}
    if case in {"short", "multiple"}:
        labels["C"] = "Team_Type"
    if case == "multiple":
        labels["D"] = "Team_Name"
    if case == "short-key":
        labels["B"] = "Case_ID_Type"
    if case == "ambiguous":
        labels["D"] = "team"
    if case == "missing":
        del labels["C"]
    values = {"A": "Open", "B": "0012", "C": "East"}
    if case == "changed":
        values["B"] = "12"
    if case == "blank":
        values["C"] = None
    if case == "empty":
        values["C"] = ""
    if case == "multiline":
        values["C"] = "East\nWest"
    rows = ["59", "60"] if case == "duplicate" else ["59"]
    find = Mock(return_value=("B", rows, "Cases"))
    read = Mock(return_value=[values])
    monkeypatch.setattr(sheet, "_jump", Mock(return_value="selection"))
    monkeypatch.setattr(sheet, "_find_rows", find)
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    monkeypatch.setattr(summary, "_table_rows", read)
    args = (None, None, "case_id, team and status", "0012")
    if case == "short":
        assert summary.lookup_fields(*args) == (
            "Row 59 \u2014 Case_ID 0012, Team_Type East, Status Open."
        )
        return
    if case in {"blank", "empty"}:
        assert summary.lookup_fields(*args) == (
            "Row 59 \u2014 Case_ID 0012, Team is blank, Status Open."
        )
        return
    if case != "ok":
        with pytest.raises(ComputerError):
            summary.lookup_fields(*args)
        return
    assert summary.lookup_fields(*args) == (
        "Row 59 \u2014 Case_ID 0012, Team East, Status Open."
    )
    find.assert_called_once_with(
        None,
        None,
        "0012",
        target_column="B",
        include_sheet=True,
        bulk=False,
        fold_status=False,
    )
    read.assert_called_once_with(None, None, "selection", rows, labels, "Cases")


@pytest.mark.parametrize(
    "case", ["winner", "tie", "partial", "changed", "empty", "space", "line"]
)
def test_most_rows_checks_entire_filtered_group(monkeypatch, case):
    columns = {"F": "State", "B": "Team"}
    matched = Mock(return_value=(columns, "F", ["2", "3", "5", "7"], "Tasks"))
    records = [{"F": "Active", "B": v} for v in ["East", "West", "West", "West"]]
    if case == "tie":
        records[2]["B"] = "East"
    if case == "partial":
        records.pop()
    if case == "changed":
        records[2]["F"] = "Inactive"
    if case in ("empty", "space", "line"):
        records[1]["B"] = {"empty": None, "space": "West ", "line": "We\nst"}[case]
    monkeypatch.setattr(summary, "_matching_fields", matched)
    monkeypatch.setattr(sheet, "_jump", Mock(return_value="selection"))
    monkeypatch.setattr(summary, "_table_rows", Mock(return_value=records))
    args = (None, None, "Team,State", "Active")
    if case not in ("winner", "tie"):
        with pytest.raises(ComputerError):
            summary.most_rows(*args)
        return
    answer = summary.most_rows(*args)
    matched.assert_called_once_with(
        None, None, ["state", "team"], "Active", bulk=True, fold_status=False
    )
    assert answer == (
        "East and West tie for first with 2 each out of 4 rows with State Active."
        if case == "tie"
        else "West leads with 3 of 4 rows with State Active."
    )


def test_identifier_requires_agreement(monkeypatch):
    from gaia.computer.providers.windows import visual

    image = Image.new("RGB", (900, 140))
    read = Mock(side_effect=[([[("C123", None)]], None), ([[("4123", None)]], None)])
    monkeypatch.setattr(visual, "_lines", read)
    assert sheet._formula_token(image, (4, 89, 129, 111), (0, 0)) is None


def test_blank_cell_and_conflicting_quantity(monkeypatch):
    from gaia.computer.providers.windows import icons

    strip = Image.new("RGB", (132, 21), "black")
    assert sheet._uniform(strip)
    strip.putpixel((10, 10), (255, 255, 255))
    assert not sheet._uniform(strip)
    read = Mock(side_effect=["-12", "12"])
    monkeypatch.setattr(icons, "_read_image", read)
    with pytest.raises(ComputerError, match="verify the quantity"):
        sheet._integer(strip)


@pytest.mark.parametrize("value", ["", "=1+2", "A*", "A?B", "X" * 33, "A\n", 4])
def test_literal_key_only(value):
    provider = Mock()
    with pytest.raises(Refused):
        sheet.navigate(provider, "scalc", "", "invoice", "data.xlsx", value)
    provider.focus_window.assert_not_called()


@pytest.mark.parametrize(
    "case", ["one", "two", "partial", "other", "column", "duplicate", "sheet", "footer"]
)
def test_exact_results_only(case):
    cells = ["Sales", "$A$35", "EX12"]
    footer = "One result found"
    if case != "one":
        cells += ["Sales", "$A$98", "EX12"]
        footer = "2 results found"
    if case == "partial":
        cells.pop()
    elif case == "other":
        cells[-1] = "EX123"
    elif case == "column":
        cells[-2] = "$B$98"
    elif case == "duplicate":
        cells[-2] = "$A$35"
    elif case == "sheet":
        cells[-3] = "Orders"
    elif case == "footer":
        footer = "3 results found"
    lines = [footer]
    if case in ("one", "two"):
        assert sheet._matches(cells, lines, "EX12") == (
            "A",
            ["35"] if case == "one" else ["35", "98"],
        )
    else:
        with pytest.raises(ComputerError):
            sheet._matches(cells, lines, "EX12")


@pytest.mark.parametrize("column", ["B", "C", "Z", "AA", "XFD"])
def test_search_uses_the_column_in_the_result(column):
    cells = ["Returns", f"${column}$47242", "EX12"]
    assert sheet._matches(cells, ["One result found"], "EX12") == (
        column,
        ["47242"],
    )


@pytest.mark.parametrize(
    "address", ["$XFE$2", "$ZZZ$3", "$C$1", "$B$1048577", "$B$0", "B8", "$A$3:Z9"]
)
def test_invalid_or_header_result_is_not_a_record(address):
    with pytest.raises(ComputerError):
        sheet._matches(["Returns", address, "EX12"], ["One result found"], "EX12")


@pytest.mark.parametrize("label", ["InvoiceDate", "CustomerID", "InvoiceTotal", None])
def test_related_heading_is_not_an_identifier(label):
    assert not sheet._identifier_label(label, "invoice")
    assert sheet._identifier_label("InvoiceNo", "invoice")


def test_selected_row_with_a_one_pixel_margin():
    image = Image.new("RGB", (580, 250), "white")
    draw = ImageDraw.Draw(image)
    # Only x=9 remains uninterrupted beside a row number.
    draw.rectangle((9, 120, 45, 139), fill="blue")
    draw.rectangle((10, 124, 45, 136), fill="white")
    draw.rectangle((78, 119, 216, 140), outline="blue", width=2)
    assert sheet._selected(image, 100) == (120, 140, 78, 217)


@pytest.mark.parametrize("label", ["InvoiceNo", "InvoiceDate"])
def test_verify_found_column_before_disclosing_duplicates(monkeypatch, label):
    provider = Mock()
    info = SimpleNamespace(
        hwnd=17,
        app="scalc",
        class_name="SALFRAME",
        title="Sales.xlsx - LibreOffice Calc",
    )
    provider._target_now.return_value = info
    monkeypatch.setattr(sheet, "_find_rows", lambda *args: ("C", ["18", "20"]))
    jump = Mock(
        return_value=(
            Image.new("RGB", (300, 400)),
            (0, 0),
            (4, 89, 129, 111),
            (120, 140, 44, 104),
        )
    )
    monkeypatch.setattr(sheet, "_jump", jump)
    monkeypatch.setattr(sheet, "_formula_token", lambda *args: label)
    args = (
        provider,
        "scalc",
        "",
        "invoice, description and quantity",
        "sales.xlsx",
        "C100",
    )
    if label == "InvoiceNo":
        assert "matches 2 rows (18, 20)" in sheet.navigate(*args)
    else:
        with pytest.raises(ComputerError, match="column"):
            sheet.navigate(*args)
    assert [call.args[2] for call in jump.call_args_list] == ["A1", "C1"]


@pytest.mark.parametrize(
    "sent,releases", [(0, []), (1, [17]), (2, [70, 17]), (3, [17]), (4, [])]
)
def test_partial_find_releases_accepted_keys(sent, releases):
    import ctypes
    from ctypes import wintypes

    from gaia.computer.providers.windows.controls import _Win32

    win = object.__new__(_Win32)
    win.ctypes, win.wt = ctypes, wintypes
    win.user32 = Mock()
    win.user32.GetAsyncKeyState.return_value = 0
    win.user32.GetForegroundWindow.return_value = 42
    win.user32.GetAncestor.return_value = 42
    win.user32.SendInput.side_effect = [sent, len(releases)]
    provider = Mock(win=win)
    info = SimpleNamespace(app="scalc", hwnd=42)
    provider._target_now.return_value = info
    if sent == 4:
        sheet._open_find(provider, info, lambda: None)
    else:
        with pytest.raises(ComputerError):
            sheet._open_find(provider, info, lambda: None)
    assert win.user32.SendInput.call_count == 1 + bool(releases)
    if releases:
        batch = win.user32.SendInput.call_args.args[1]._obj
        assert [(v.u.ki.wVk, v.u.ki.dwFlags) for v in batch] == [
            (k, 2) for k in releases
        ]


def _control(name, role, x, width):
    return SimpleNamespace(
        name=name,
        control_type=role,
        rect=(x, 50, x + width, 74),
        focusable=True,
        read_only=False,
        is_password=False,
    )


@pytest.mark.parametrize(
    "case", ["ready", "password", "duplicate", "wrong row", "disabled", "stale"]
)
def test_unique_address_field(case):
    field = _control("Z98", 50004, 12, 90)
    field.is_password = case == "password"
    props = {
        "enabled": case != "disabled",
        "offscreen": False,
        "value": "Y7" if case == "stale" else "Z98",
    }
    rows = [
        (field, props, None),
        (_control("Z98", 50003, 10, 110), props, None),
        (_control("Formula", 50000, 160, 20), props, None),
        (_control("Function Wizard", 50000, 123, 20), props, None),
    ]
    if case == "duplicate":
        rows.append(rows[0])
    if case == "wrong row":
        rows[-1][0].rect = (122, 155, 146, 179)
    ui = Mock()
    ui.walk.return_value = rows
    if case == "ready":
        assert sheet._address(ui, 20)[0] is field
    else:
        with pytest.raises(Refused):
            sheet._address(ui, 20)


def test_lost_focus_never_types_or_submits(monkeypatch):
    provider = Mock()
    info = SimpleNamespace(hwnd=17, app="scalc")
    provider._target_now.return_value = info
    provider.input_guard.checkpoint.return_value = (10, lambda: None)
    provider.win.foreground.return_value = 17
    provider.win.click.return_value = 20
    ui = Mock()
    ui.auto.CompareElements.return_value = False
    provider._com = lambda fn: fn(ui)
    field = Mock()
    field.name = "B12"
    field.centre.return_value = (90, 70)
    monkeypatch.setattr(sheet, "_address", lambda *args: (field, Mock()))
    with pytest.raises(Refused, match="lost focus"):
        sheet._jump(provider, info, "A10")
    provider.win.type_query.assert_not_called()
    provider.win._send_pair.assert_not_called()


def test_selected_row_requires_a_joined_outline():
    image = Image.new("RGB", (500, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 120, 42, 139), fill="blue")
    with pytest.raises(ComputerError):
        sheet._selected(image, 100)
    draw.rectangle((80, 119, 220, 140), outline="blue", width=2)
    top, bottom, left, right = sheet._selected(image, 100)
    assert top == 120 and bottom == 140 and left == 80 and right == 221
    draw.rectangle((8, 180, 42, 199), fill="blue")
    draw.rectangle((80, 179, 220, 200), outline="blue", width=2)
    with pytest.raises(ComputerError):
        sheet._selected(image, 100)


def test_summary_requires_exact_sign_and_requested_column():
    cells = [
        "Sales",
        "$D$20",
        "-80995",
        "Sales",
        "$A$3",
        "80995",
        "Sales",
        "$D$19",
        "80995",
    ]
    lines = ["3 results found"]
    for key, row in [("80995", "19"), ("-80995", "20")]:
        assert sheet._matches(cells, lines, key, target_column="D") == ("D", [row])
    with pytest.raises(ComputerError):
        sheet._matches(cells, lines, "80995", target_column="B")
    with pytest.raises(ComputerError):
        sheet._matches(cells[:-3], lines, "80995", target_column="D")
    cells[0] = "Other"
    with pytest.raises(ComputerError):
        sheet._matches(cells, lines, "80995", target_column="D")


@pytest.mark.parametrize(
    "stat, field, row, key",
    [
        ("return", "Price", "", None),
        ("cancellation", "Quantity,InvoiceNo", "", "X"),
        ("cancellation", "Quantity,InvoiceNo", "", "C:"),
        ("cancellation", "Quantity,InvoiceNo", "", "C:DE:FR"),
        ("prefix_min", "Quantity,InvoiceNo", "", "C:France"),
        ("prefix_max", "Quantity,InvoiceNo", "", "3"),
        ("prefix_min", "Quantity,InvoiceNo", "12", "C"),
        ("prefix_min", "Quantity", "", "X"),
        ("prefix_min", "Quantity,InvoiceNo", "", None),
        ("sum", "Cost", "", None),
        ("min", "=D2", "", None),
        ("max", "Total", "1", None),
        ("max", "Total", "", "A3"),
    ],
)
def test_bad_summary_never_focuses(stat, field, row, key):
    provider = Mock()
    with pytest.raises(Refused):
        sheet.navigate(provider, "scalc", row, field, "Book.xlsx", key, stat)
    provider.focus_window.assert_not_called()


@pytest.mark.parametrize(
    "bad", ["Min: 1.2", "Min: 5,000", "Min: 7; Min: 8", "Max: 8", "Min: --2"]
)
def test_summary_rejects_unclear_numbers(bad):
    assert summary._parse("Average: 8; Min: -80995; Sum: 9", "Min") == "-80995"
    with pytest.raises(ComputerError):
        summary._parse(bad, "Min")


@pytest.mark.parametrize("enabled", [True, False])
def test_restore_original_summary_after_disagreement(monkeypatch, enabled):
    option = Mock()
    before = "Sum: 42" + ("; Max: 12" if enabled else "")
    monkeypatch.setattr(summary, "_panel", Mock())
    monkeypatch.setattr(summary, "_option", option)
    monkeypatch.setattr(
        summary, "_text", Mock(side_effect=[before, "Max: 12", "Max: 2", before])
    )
    with pytest.raises(ComputerError, match="disagree"):
        summary._extreme(Mock(), Mock(), Mock(), "Maximum")
    assert [call.kwargs for call in option.call_args_list] == (
        [] if enabled else [{}, {"restoring": True}]
    )


@pytest.mark.parametrize(
    "key, fields",
    [
        (None, "units,order"),
        ("X2", "units"),
        ("X2", "=A2,id"),
        ("X2", "units,customer,order"),
    ],
)
def test_invalid_sum_never_focuses(key, fields):
    provider = Mock()
    with pytest.raises(Refused):
        sheet.navigate(provider, "scalc", "", fields, "Book.xlsx", key, "sum")
    provider.focus_window.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "duplicate heading",
        "wrong key",
        "decimal",
        "blank",
        "missing",
        "sparse",
        "incomplete",
    ],
)
def test_reconcile_never_sums_partial_or_ambiguous_rows(monkeypatch, case):
    labels = {"C": "OrderNo", "A": "Units"}
    if case == "duplicate heading":
        labels["D"] = "OrderID"
    rows = [str(n) for n in range(2, 29, 2)] if case == "sparse" else ["26", "2", "3"]
    jump = Mock()
    monkeypatch.setattr(sheet, "_jump", jump)
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))
    monkeypatch.setattr(sheet, "_find_rows", Mock(return_value=("C", rows, "Sales")))
    value = {"decimal": "4.2", "blank": "", "missing": None}.get(case, "-1234")
    last = {"C": "Y2" if case == "wrong key" else "X2", "A": value}
    group = Mock(
        side_effect=[
            [{"C": "X2", "A": "1200"}, {"C": "X2", "A": "34"}],
            [] if case == "incomplete" else [last],
        ]
    )
    monkeypatch.setattr(summary, "_read_group", group)
    monkeypatch.setattr(summary, "_table_rows", Mock(return_value=[]))
    if case == "ok":
        assert summary.reconcile(Mock(), Mock(), "units,order", "X2") == (
            "0 units across 3 rows for Order X2. Positive entries total 1,234 and negative entries total -1,234."
        )
        assert [x.args[2] for x in jump.call_args_list] == ["A1", "A2", "A26"]
    else:
        with pytest.raises(ComputerError):
            summary.reconcile(Mock(), Mock(), "units,order", "X2")
        if case in ("sparse", "duplicate heading"):
            group.assert_not_called()


def test_short_totals_keep_identifiers_signs_and_non_quantity_fields():
    answer = summary._total_answer
    assert (
        answer("InvoiceNo", "001", "Quantity", 40, 0, 7)
        == "40 units across 7 rows for Invoice 001."
    )
    assert (
        answer("InvoiceNo", "C1", "Units", 0, -1, 1)
        == "-1 unit across 1 row for Invoice C1."
    )
    assert (
        answer("Region", "NW", "Cost", 0, 0, 2)
        == "Cost totals 0 across 2 rows for Region NW."
    )


@pytest.mark.parametrize("changed", ["address", "pid", "type", "focus", "none"])
def test_group_stops_at_unverified_cell(changed):
    ui = Mock()
    u = ui.U
    provider = Mock()
    info = SimpleNamespace(pid=70, app="scalc", hwnd=22)
    provider._target_now.return_value = info
    provider.win.foreground.return_value = 23 if changed == "focus" else 22
    provider._com = lambda read: read(ui)
    u.tagPOINT = lambda x, y: (x, y)

    def point(coords, req):
        x, y = coords
        col = "A" if x < 100 else "B"
        row = "2" if y < 120 else "3"
        bad = col == "B" and row == "3"
        props = {
            u.UIA_ProcessIdPropertyId: 71 if bad and changed == "pid" else 70,
            u.UIA_ControlTypePropertyId: 50020 if bad and changed == "type" else 50029,
            u.UIA_NamePropertyId: "B4" if bad and changed == "address" else col + row,
            u.UIA_ValueValuePropertyId: "X2" if col == "A" else "6",
            u.UIA_BoundingRectanglePropertyId: (
                0 if col == "A" else 100,
                100 if row == "2" else 120,
                100,
                20,
            ),
        }
        return SimpleNamespace(GetCachedPropertyValue=props.get)

    ui.auto.ElementFromPointBuildCache = point
    selection = (Image.new("RGB", (300, 200)), (0, 0), None, (100, 120, 0, 100))
    args = (provider, info, selection, ["2", "3"], {"A", "B"})
    if changed == "focus":
        with pytest.raises(Refused):
            summary._read_group(*args)
    else:
        assert summary._read_group(*args) == [{"A": "X2", "B": "6"}] * (
            2 if changed == "none" else 1
        )


@pytest.mark.parametrize("case", ["ready", "changed", "limit"])
def test_verified_search_dialog_can_span_multiple_pages(case):
    ui = Mock()
    found = ui.auto.ElementFromHandle.return_value.FindAllBuildCache.return_value
    cells = [value for row in range(2, 477) for value in ("Sales", f"$B${row}", "X1")]
    found.Length = 3 * 3073 if case == "limit" else len(cells)

    def item(i):
        def get(prop):
            if (
                i == 1300
                and case == "changed"
                and prop == ui.U.UIA_ValueValuePropertyId
            ):
                return "mismatch"
            return cells[i]

        return SimpleNamespace(GetCachedPropertyValue=get)

    found.GetElement.side_effect = item
    assert sheet._result_cells(ui, 23) == (cells if case == "ready" else [])
    if case == "limit":
        found.GetElement.assert_not_called()


@pytest.mark.parametrize(
    "case",
    ["ready", "lost focus", "changed heading", "wrong identifier", "decimal", "cancel"],
)
def test_scattered_matching_rows_require_complete_verified_table(monkeypatch, case):
    provider = Mock()
    info = SimpleNamespace(hwnd=12, app="scalc")
    ui = Mock()
    provider._target_now.return_value = info
    provider.win.foreground.return_value = 12
    provider._com = lambda read: read(ui)
    rows = [str(2 + i * 1000) for i in range(475)]
    monkeypatch.setattr(
        sheet, "_find_rows", Mock(return_value=("B", rows[::-1], "Sales"))
    )
    jump = Mock()
    monkeypatch.setattr(sheet, "_jump", jump)
    labels = {"B": "StockCode", "AA": "Quantity"}
    monkeypatch.setattr(summary, "_row", Mock(return_value=labels))

    def cell(col, row):
        if row == "1":
            return "other" if case == "changed heading" else labels[col]
        if row == rows[-1]:
            if case == "lost focus":
                provider.win.foreground.return_value = 15
            if case == "wrong identifier" and col == "B":
                return "X3"
            if case == "decimal" and col == "AA":
                return "6.7"
        return "X2" if col == "B" else ("-2" if row == rows[0] else "1")

    bind = Mock(return_value=cell)
    monkeypatch.setattr(summary, "_calc_table", bind)
    if case == "cancel":
        ui.cancel.check.side_effect = [None, Refused("interrupted")]
    if case == "ready":
        assert summary.reconcile(provider, info, "quantity,stock", "X2") == (
            "472 units across 475 rows for Stock code X2. Positive entries total 474 and negative entries total -2."
        )
        bind.assert_called_once_with(info, jump.return_value, "2", "Sales")
        assert [a.args[2] for a in jump.call_args_list] == ["A1", "A2"]
    else:
        with pytest.raises(ComputerError):
            summary.reconcile(provider, info, "quantity,stock", "X2")


def test_calc_truncated_search_cannot_be_reported_as_complete():
    cells = [v for n in range(2, 1002) for v in ("Retail", f"$B${n}", "85123A")]
    lines = ["2381 results found (only 1000 are listed)"]
    with pytest.raises(ComputerError, match="every search result"):
        sheet._matches(cells, lines, "85123A", target_column="B")


@pytest.mark.parametrize("case", ["ok", "hidden", "duplicate", "truncated"])
def test_visible_search_count_matches_all_rows(case):
    ui = Mock()
    labels = ui.auto.ElementFromHandle.return_value.FindAll.return_value
    labels.Length = 2 if case == "duplicate" else 1
    labels.GetElement.return_value = SimpleNamespace(
        CurrentIsOffscreen=case == "hidden",
        CurrentName=(
            "289 results found (only 20 are listed)"
            if case == "truncated"
            else "289 results found"
        ),
    )
    footer = sheet._result_labels(ui, 10)
    cells = [v for n in range(2, 291) for v in ("Data", f"$B${n}", "AA")]
    if case == "ok":
        assert len(sheet._matches(cells, footer, "AA")[1]) == 289
    else:
        with pytest.raises(ComputerError):
            sheet._matches(cells, footer, "AA")


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing",
        "duplicate",
        "switched",
        "wrong column",
        "nonmatch",
        "footer",
        "repeated page",
        "empty",
        "order",
        "limit",
        "partial",
        "no exact",
        "too far",
    ],
)
def test_paginated_calc_search_requires_a_complete_chain(fault):
    def fetch(first):
        starts.append(first)
        if len(starts) == 1:
            cells = [
                item for r in range(2, 1002) for item in ("Data", f"$D${r}", "X2a")
            ]
            if fault == "partial":
                cells.pop()
            if fault == "order":
                cells[1], cells[4] = cells[4], cells[1]
            if fault == "duplicate":
                cells[4] = cells[1]
            total = 4001 if fault == "limit" else 1002
            return cells, [f"{total} results found (only 1000 are listed)"]
        cells = ["Data", "$D$1005", "X2", "Data", "$D$1020", "X2"]
        if fault == "missing":
            return cells[:3], ["One result found"]
        if fault == "empty":
            return [], []
        if fault == "footer":
            return cells, ["3 results found"]
        if fault == "switched":
            cells[3] = "Other"
        if fault == "wrong column":
            cells[1] = "$B$1005"
        if fault == "nonmatch":
            cells[2] = "Y2"
        if fault == "no exact":
            cells[2] = cells[5] = "X20"
        if fault == "too far":
            cells[4] = "$D$1048577"
        if fault == "repeated page":
            cells[1] = "$D$1001"
        return cells, ["2 results found"]

    starts = []
    if fault:
        with pytest.raises(ComputerError):
            sheet._paged_matches(fetch, "D", "X2", "Data")
    else:
        assert sheet._paged_matches(fetch, "D", "X2", "Data") == (
            "D",
            ["1005", "1020"],
            "Data",
        )
        assert starts == [2, 1002]


@pytest.mark.parametrize(
    "column,first", [("XFE", 2), ("A", 1), ("x", 2), ("B", 1048576), ("D2:D", 2)]
)
def test_invalid_range_never_opens_replace_dialog(column, first):
    provider = Mock()
    with pytest.raises(Refused):
        sheet._range_results(provider, Mock(), column, first, "X2")
    provider.win.top_windows.assert_not_called()
