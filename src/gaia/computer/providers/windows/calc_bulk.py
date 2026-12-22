# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Scan bound columns via the active Calc frame's UNO automation bridge."""

from array import array
from collections import Counter

from gaia.computer.errors import ComputerError, Refused
from gaia.computer.providers.windows.spreadsheet import matches_filter


def _handle(frame):
    # XSystemDependentWindowPeer.SYSTEM_WIN32 returns a signed 32-bit HWND.
    return (
        int(frame.getContainerWindow().getWindowHandle(array("b", [0]), 1)) & 0xFFFFFFFF
    )


def _frame(desktop, hwnd, *, probe=False):
    frames = desktop.getFrames()
    matches = []
    for i in range(frames.getCount()):
        frame = frames.getByIndex(i)
        if _handle(frame) == hwnd:
            matches.append(frame)
    if probe and not matches:
        return None
    if len(matches) != 1:
        raise Refused("Calc automation cannot identify this workbook window.")
    return matches[0]


def exposes_window(provider, hwnd):
    """Separate Calc profiles may be absent from the registered UNO desktop."""
    from comtypes.client import CreateObject

    def probe(ui):
        ui.cancel.check()
        manager = CreateObject("com.sun.star.ServiceManager", dynamic=True)
        desktop = manager.createInstance("com.sun.star.frame.Desktop")
        return _frame(desktop, hwnd, probe=True) is not None

    return provider._com(probe)


def _last_row(tab):
    cursor = tab.createCursor()
    cursor.gotoEndOfUsedArea(False)
    return cursor.getRangeAddress().EndRow


def _read(tab, columns, key, check, *, metric=None, fold_status=False):
    last = _last_row(tab)
    if not 1 <= last < 1048576:
        raise ComputerError("Cannot verify the used spreadsheet range.")
    indices = []
    for col in columns:
        index = 0
        for letter in col:
            index = index * 26 + ord(letter) - 64
        indices.append(index - 1)

    def read(index, start, end):
        check()
        values = tab.getCellRangeByPosition(index, start, index, end).getDataArray()
        if len(values) != end - start + 1 or any(len(row) != 1 for row in values):
            raise ComputerError("Incomplete spreadsheet results.")
        return values

    def verify():
        if _last_row(tab) != last or any(
            read(index, 0, 0)[0][0] != label
            for index, label in zip(indices, columns.values())
        ):
            raise Refused("The spreadsheet range or headings changed.")

    verify()
    counts = Counter()
    country = ""
    if metric == "cancellation":
        key, _, country = key.partition(":")
    best = second = None
    ties = 0
    for start in range(1, last + 1, 16384):
        end = min(last, start + 16383)
        filters, groups, *extra = (read(i, start, end) for i in indices)
        if len(extra) != int(bool(country)):
            raise ComputerError("Cannot verify the requested spreadsheet filters.")
        for number, ((value,), (group,)) in enumerate(zip(filters, groups), start + 1):
            if country:
                region = extra[0][number - start - 1][0]
                if not isinstance(region, str):
                    raise ComputerError("Unreadable Country column.")
                if region.strip().casefold() != country.casefold():
                    continue
            if metric:
                # Prefixes start with a letter. Numeric cells cannot match.
                if type(value) in (int, float):
                    continue
                if not isinstance(value, str):
                    raise ComputerError("Unreadable prefix column.")
                if (
                    metric == "cancellation"
                    and value.startswith(key)
                    and not (value[1:].isascii() and value[1:].isdecimal())
                ):
                    raise ComputerError(
                        "Cannot verify the cancellation numbering scheme."
                    )
                if not value.startswith(key):
                    continue
                if (
                    type(group) not in (float, int)
                    or not -(2**53) < group < 2**53
                    or int(group) != group
                ):
                    raise ComputerError(
                        "Expected a whole number on every matching row."
                    )
                candidate = int(group)
                if best is None or (
                    candidate > best[0]
                    if metric == "prefix_max"
                    else candidate < best[0]
                ):
                    best = (candidate, number, value)
                    ties = 1
                    second = None
                elif candidate == best[0]:
                    ties += 1
                    # Bound memory even when every record ties.
                    second = (number, value) if ties == 2 else None
                continue
            # UNO returns raw numbers, not the formatted text in Find All.
            # Mixing them could silently omit matches such as zero-padded IDs.
            if not isinstance(value, str):
                raise ComputerError("The filter column must contain text values.")
            if not matches_filter(value, key, fold_status):
                continue
            if (
                not isinstance(group, str)
                or not group
                or group.strip() != group
                or not group.isprintable()
            ):
                raise ComputerError("Cannot verify every matching spreadsheet row.")
            counts[group] += 1
            if len(counts) > 65536:
                raise ComputerError("Too many distinct spreadsheet groups.")
    verify()
    if metric:
        if best is None:
            return None  # Complete scan with no matches, not a failed read.
        return (*best, ties, second)
    if not counts:
        raise ComputerError("No exact value matched the selected column.")
    return counts


def scan_columns(provider, info, name, columns, key, *, metric=None, fold_status=False):
    """Read just the bound columns. Never open a file or switch documents."""
    from comtypes.client import CreateObject

    watch = provider.input_guard.watch()

    def current():
        watch()
        if (
            provider.win.foreground() != info.hwnd
            or provider._target_now(info.app) != info
        ):
            raise Refused("The spreadsheet lost focus.")

    def scan(ui):
        current()
        manager = CreateObject("com.sun.star.ServiceManager", dynamic=True)
        frame = _frame(manager.createInstance("com.sun.star.frame.Desktop"), info.hwnd)
        controller = frame.getController()
        tab = controller.getActiveSheet()

        def check():
            ui.cancel.check()
            current()
            if (
                _handle(frame) != info.hwnd
                or frame.getTitle() != info.title
                or frame.getController().getActiveSheet().getName() != name
                or tab.getName() != name
            ):
                raise Refused("The spreadsheet window or tab changed.")

        check()
        result = _read(tab, columns, key, check, metric=metric, fold_status=fold_status)
        if not controller.getModel().isReadonly() and result != _read(
            tab, columns, key, check, metric=metric, fold_status=fold_status
        ):
            raise Refused("The spreadsheet results changed.")
        check()
        return result

    result = provider._com(scan, timeout=25.0)
    current()
    return result
