# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise the worker through two foreground changes without opening files."""

from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import pytest
from PIL import Image

from gaia.computer import app_worker
from gaia.computer.errors import ComputerError, Refused, UserInterrupted
from gaia.computer.gate import Gate, PersonApproval
from gaia.computer.model import Level
from gaia.computer.providers.windows import (
    controls,
    sheet_summary,
    spreadsheet,
    windows,
)


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "spoken",
        "spoken collision",
        "spoken xlsm collision",
        "spoken late collision",
        "spoken late xlsm collision",
        "first in front",
        "second in front",
        "second formula in front",
        "second interrupted",
        "first replaced",
        "reverse",
        "tie",
        "negative",
        "decimal",
        "missing",
        "wrong owner",
        "same handle",
        "changed",
        "replaced",
        "permission",
        "unsupported",
        "interrupted",
        "after second",
        "malformed",
        "ambiguous period",
        "ambiguous negative",
        "boundary",
        "mixed sources",
        "accessible",
        "formula",
        "different formula",
        "unsafe formula",
        "unreadable",
    ],
)
def test_comparison_uses_one_live_grant_and_an_unbroken_input_watch(monkeypatch, case):
    monkeypatch.setattr(app_worker.sys, "platform", "win32")
    monkeypatch.setattr(app_worker, "simulated", lambda: False)
    monkeypatch.delenv("GAIA_MANAGED_SITE_URL", raising=False)
    monkeypatch.setattr(windows, "_DpiAware", nullcontext)
    monkeypatch.setattr(spreadsheet, "_formula_crop", lambda frame: True)
    gate = Gate()
    approval = PersonApproval("operator")
    gate.set_level(Level.APPS, approval, keep=False)
    requested = ["Audit East.xlsx", "Audit West.xlsx"]
    titles = dict(zip([51, 52], requested))
    values = {
        "tie": ("3", "3.0"),
        "negative": ("−9", "-7"),
        "decimal": ("1.10", "1.04"),
        "malformed": ("1,000", "81"),
        "ambiguous period": ("1.234", "900"),
        "ambiguous negative": ("-123.456", "-800"),
        "boundary": ("999999999999999.99999999", "-999999999999999.99999999"),
    }.get(case, ("309", "164"))
    if case == "reverse":
        requested.reverse()
    active = 0
    if case == "first in front":
        active = 51
    if case.startswith("second ") or case == "first replaced":
        active = 52
    marker = 0
    watch = []
    activated = []
    reads = []

    def check(expected):
        if expected != marker:
            raise UserInterrupted("Interrupted")

    def input_watch():
        initial = marker
        watch.append(initial)
        return lambda: check(initial)

    def lookup(title):
        if case == "missing" and title == requested[1]:
            raise Refused("No matching window")
        handle = 51 if title == titles[51] else 52
        if case == "same handle":
            handle = 51
        if reads and case == "replaced" and handle == 52:
            handle = 73
        if reads and case == "first replaced" and handle == 51:
            handle = 73
        if len(reads) == 2 and case == "changed" and handle == 51:
            handle = 82
        return controls.WindowInfo(
            handle, 32, "other" if case == "wrong owner" else "scalc", title
        )

    def activate(hwnd, check_document, *, activation_only, on_focus_input):
        nonlocal active, marker
        check_document()
        assert activation_only and gate.tier("scalc") is not None
        assert provider.window_targets["scalc"].hwnd == hwnd
        active = hwnd
        activated.append(hwnd)
        marker += 1
        on_focus_input(marker)
        check_document()
        return True

    def facts(source, info, frame, origin, recapture, *, include_formula):
        nonlocal marker
        assert source is provider and info.hwnd == active
        assert not include_formula
        reads.append(active)
        if case == "unreadable":
            raise Refused("No verified selection")
        recapture()
        if case in ("interrupted", "second interrupted") or (
            case == "after second" and len(reads) == 2
        ):
            marker += 1
        if case == "permission":
            gate.deny_app("scalc")
        accessible = case == "accessible" or (
            case in ("mixed sources", "second in front") and active == 51
        )
        source_label = "Windows accessibility" if accessible else "Windows OCR"
        return ("A5" if active == 51 else "C3"), None, values[active - 51], source_label

    def formula(frame, recapture):
        reads.append(active)
        recapture()
        if case == "unsafe formula":
            return "not a formula"
        if case in ("different formula", "second formula in front") and active == 52:
            return "=D1"
        return "=F2"

    monkeypatch.setattr(sheet_summary, "_cell_facts", facts)
    monkeypatch.setattr(spreadsheet, "selected_formula", formula)
    provider = SimpleNamespace(
        window_targets={},
        _visible=lambda owner: bool(gate.tier(owner)),
        input_guard=SimpleNamespace(watch=input_watch, check_since=check),
        document_window=lookup,
        _window_guard=lambda info: lambda: None,
        _check_window=lambda hwnd: None,
        _capture_window=lambda info: (Image.new("RGB", (40, 30)), (2, 4), lambda: None),
        _outline=SimpleNamespace(mark=lambda hwnd: None),
        win=SimpleNamespace(
            text=titles.get,
            foreground=lambda: active,
            window_frame=lambda hwnd: (2, 4, 40, 30),
            top_windows=lambda: [51, 52],
        ),
        focus_window=activate,
    )
    if case.startswith("spoken"):
        titles[53] = "Audit West.xlsm" if "xlsm" in case else "Audit West.ods"

        def visible_handles():
            if "collision" in case and ("late" not in case or reads):
                return [51, 52, 53]
            return [51, 52]

        provider.win.top_windows = visible_handles
        provider._window_app = lambda hwnd: "scalc"
        provider.workbook_names = MethodType(
            controls.ControlProvider.workbook_names, provider
        )
    provider._read_sheet = MethodType(controls.ControlProvider._read_sheet, provider)
    worker = app_worker.AppSession(
        SimpleNamespace(
            gate=gate,
            app_for=lambda name: "other" if case == "unsupported" else "scalc",
            _enter=lambda kind: [provider],
            _check_cancelled=lambda: None,
        )
    )
    request = dict(
        operation="controls",
        app="LibreOffice Calc",
        query="visual question",
        _turn=1,
        _cell_pair=(
            ["audit east", "AUDIT WEST"] if case.startswith("spoken") else requested
        ),
        _compare="formulas" if "formula" in case else "values",
    )
    expected = {
        "valid": "Audit East.xlsx is higher by 145.",
        "spoken": "Audit East.xlsx is higher by 145.",
        "first in front": "Audit East.xlsx is higher by 145.",
        "second in front": "Audit East.xlsx is higher by 145.",
        "second formula in front": "The formulas differ.",
        "mixed sources": "Audit East.xlsx is higher by 145.",
        "accessible": "Audit East.xlsx is higher by 145.",
        "boundary": "Audit East.xlsx is higher by 1999999999999999.99999998.",
        "reverse": "Audit East.xlsx is higher by 145.",
        "tie": "Both values are equal.",
        "negative": "Audit West.xlsx is higher by 2.",
        "decimal": "Audit East.xlsx is higher by 0.06.",
        "formula": "The formulas match.",
        "different formula": "The formulas differ.",
    }
    if case in expected:
        result = worker.dispatch(request, approval)
        assert result["confirmed"]
        if case in ("mixed sources", "second in front"):
            assert result["sources"] == ["Windows accessibility", "Windows OCR"]
            assert result["source"] == "Windows accessibility + OCR"
        else:
            source = "Windows accessibility" if case == "accessible" else "Windows OCR"
            assert result["source"] == source
            assert result["sources"] == [source, source]
        assert result["observation"].startswith(expected[case])
        assert result["workbooks"] == requested
        assert result["comparison"] == request["_compare"]
        if case == "first in front":
            assert reads == [51, 52] and activated == [52]
        elif case in ("second in front", "second formula in front"):
            assert reads == [52, 51] and activated == [51]
            detail = (
                "Audit East.xlsx =F2 · Audit West.xlsx =D1"
                if "formula" in case
                else "Audit East.xlsx A5 = 309 · Audit West.xlsx C3 = 164"
            )
            assert result["observation"].endswith(detail)
        else:
            assert reads == activated == ([52, 51] if case == "reverse" else [51, 52])
        assert watch == [0]
        if case in ("valid", "reverse"):
            assert "Audit East.xlsx A5 = 309" in result["observation"]
            assert "Audit West.xlsx C3 = 164" in result["observation"]
    else:
        with pytest.raises(ComputerError):
            worker.dispatch(request, approval)
        if case in {"second interrupted", "first replaced"}:
            assert reads == [52] and not activated
        elif case in {"spoken collision", "spoken xlsm collision"}:
            assert not reads and not activated
        elif case in {"spoken late collision", "spoken late xlsm collision"}:
            assert reads == [51] and activated == [51]
        elif case in {"wrong owner", "missing", "same handle", "unsupported"}:
            assert not activated
        elif case not in {"changed", "after second", "unsafe formula"}:
            assert activated == [51]
    assert not provider.window_targets
    assert gate.tier("scalc") is None


@pytest.mark.parametrize("suffix", ["xls", "xlsx", "ods"])
def test_spoken_names_require_one_complete_visible_calc_stem_each(suffix):
    provider = controls.ControlProvider()
    captions = {
        41: "*Audit East." + suffix + " — LibreOffice Calc",
        42: "AUDIT WEST.ods (read-only) - Calc",
        43: "Audit West Old.xlsx - LibreOffice Calc",
        44: "Audit East.ods - Copy.xlsx - LibreOffice Calc",
        45: "Audit West.xls - Excel",
        46: "Archive - Audit West.xlsx - LibreOffice Calc",
    }
    provider._win = SimpleNamespace(
        top_windows=lambda: list(captions), text=captions.get
    )
    provider._window_app = lambda hwnd: "excel" if hwnd == 45 else "scalc"
    assert provider.workbook_names(["audit west", "Audit East"]) == [
        "AUDIT WEST.ods",
        "Audit East." + suffix,
    ]
    for name in ("Audit", "West", "Other"):
        with pytest.raises(Refused, match="No unique"):
            provider.workbook_names([name, "Audit East"])
    for competing in (
        "Audit West.ods",
        "Audit West.xlsm",
        "Audit West",
        "Audit West.csv",
    ):
        captions[47] = competing + " - Calc"
        with pytest.raises(Refused, match="No unique"):
            provider.workbook_names(["Audit West", "Audit East"])


@pytest.mark.parametrize(
    "titles",
    [
        [],
        None,
        ["A.xlsx"],
        ["A.xlsx", "B.xlsx", "C.xlsx"],
        ["A.xlsx", "a.XLSX"],
        ["../A.xlsx", "B.xlsx"],
        [None, "A.xlsx"],
        ["A.txt", "B.xlsx"],
        ["A", "B.xlsx"],
        ["A", "a"],
        ["A\n.xlsx", "B.xlsx"],
        ["D.xlsx|X", "B.xlsx"],
    ],
)
def test_invalid_pair_cannot_start_a_window_read(titles):
    with pytest.raises(Refused):
        sheet_summary.compare_selections(None, titles, "values")


@pytest.mark.parametrize(
    "caption, valid",
    [
        ("East.xlsx", True),
        ("*East.xlsx - LibreOffice Calc", True),
        ("• East.xlsx (read-only) — Calc", True),
        ("East.xlsx - Copy.xlsx - LibreOffice Calc", False),
        ("East.xlsx - Copy.ods", False),
        ("East.xlsx — Calc - LibreOffice Calc", False),
        ("East.xlsx - LibreOffice Calc (2)", False),
        ("East.xlsx - Other", False),
    ],
)
def test_compare_requires_the_exact_calc_document_before_activating(caption, valid):
    provider = controls.ControlProvider()
    titles = {51: caption, 52: "West.xlsx - LibreOffice Calc"}
    provider._win = SimpleNamespace(
        top_windows=lambda: [51, 52], text=titles.get, foreground=lambda: 52
    )
    provider._window_app = lambda hwnd: "scalc"
    provider._window_info = lambda hwnd: controls.WindowInfo(
        hwnd, 32, "scalc", titles[hwnd]
    )
    provider.input_guard = SimpleNamespace(watch=lambda: lambda: None)
    provider._visible = lambda app: app == "scalc"
    provider._check_window = lambda hwnd: None
    provider._read_sheet = lambda *args, **kwargs: pytest.fail("unexpected activation")
    if valid:
        assert provider.document_window("EAST.xlsx").hwnd == 51
        provider.target_window("scalc", "East.xlsx")
        assert provider.window_targets["scalc"].hwnd == 51
    else:
        with pytest.raises(Refused, match="No unique"):
            sheet_summary.compare_selections(
                provider, ["East.xlsx", "West.xlsx"], "values"
            )
        assert not provider.window_targets
        with pytest.raises(Refused, match="No unique"):
            provider.target_window("scalc", "East.xlsx")
        assert provider.window_targets["scalc"] is None
