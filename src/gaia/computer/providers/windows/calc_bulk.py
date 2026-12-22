# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Scan bound columns via the active Calc frame's UNO automation bridge."""

import hashlib
import re
from array import array
from collections import Counter
from time import monotonic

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


def _blocks(last):
    for start in range(1, last + 1, 16384):
        yield start, min(last, start + 16383)


def _prefix_blocks(tab, column, index, last):
    """Read-only Calc sheets can skip numeric IDs for letter-prefix searches."""
    source = tab.getCellRangeByPosition(index, 1, index, last)
    # UNO CellFlags.STRING | FORMULA. A formula can return text.
    ranges = source.queryContentCells(4 | 16)
    count = ranges.getCount()
    # Dense or highly fragmented columns are cheaper to stream sequentially.
    if not 0 < count <= 4096 or "," in tab.getName():
        return _blocks(last)
    cells = ranges.computeFunction(3)  # GeneralFunction.COUNT (nonempty)
    if cells > last // 4:
        return _blocks(last)
    # A single string avoids a COM proxy round trip per address. Verify the
    # native range count, bounds, order and cell count before skipping rows.
    addresses = ranges.getRangeAddressesAsString().split(",")
    pattern = re.compile(rf"(.+)\.{column}([0-9]{{1,7}})(?::{column}([0-9]{{1,7}}))?")
    blocks = []
    previous = covered = 0
    sheet = None
    for address in addresses:
        match = pattern.fullmatch(address)
        if not match or (sheet is not None and sheet != match[1]):
            raise ComputerError("Cannot verify spreadsheet range addresses.")
        sheet = match[1]
        start, end = int(match[2]) - 1, int(match[3] or match[2]) - 1
        if not previous < start <= end <= last:
            raise ComputerError("Invalid spreadsheet range order.")
        covered += end - start + 1
        previous = end
        # Bridge short numeric gaps to amortize COM calls.
        if blocks and start - blocks[-1][1] <= 96:
            start = blocks.pop()[0]
        while end - start >= 16384:
            blocks.append((start, start + 16383))
            start += 16384
        blocks.append((start, end))
    if len(addresses) != count or covered != cells:
        raise ComputerError("Incomplete spreadsheet range coverage.")
    return blocks


def count_blanks(indices, last, read):
    """Count empty cells from complete, ordered column blocks."""
    if len(indices) not in (1, 2):
        raise ComputerError("Expected one column and an optional grouping.")
    groups = Counter()
    missing = 0
    # Sparse prefix scans omit empty cells, precisely what we need here.
    for start, end in _blocks(last):
        labels = None
        for offset, (value,) in enumerate(read(indices[0], start, end)):
            if type(value) in (int, float):
                continue
            if not isinstance(value, str):
                raise ComputerError("Unreadable spreadsheet cell.")
            if value.strip():
                continue
            missing += 1
            if len(indices) == 1:
                continue
            # Fetch group labels only for blocks containing missing data.
            if labels is None:
                labels = read(indices[1], start, end)
            label = labels[offset][0]
            if (
                not isinstance(label, str)
                or not label.strip()
                or not label.isprintable()
                or len(label) > 60
            ):
                raise ComputerError("Cannot verify a group label for a blank cell.")
            groups[label.strip()] += 1
            if len(groups) > 10000:
                raise ComputerError("Too many distinct groups to verify.")
    return (missing, last, groups) if len(indices) == 2 else (missing, last)


def _read(
    tab,
    columns,
    key,
    check,
    *,
    metric=None,
    fold_status=False,
    readonly=False,
    tie_rank=2,
):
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
    if metric == "blank_count":
        result = count_blanks(indices, last, read)
        verify()
        return result
    counts = Counter()
    country = ""
    ranked = metric in ("rank_distinct", "rank_cancellations")
    distinct = ranked or metric in ("prefix_distinct", "distinct_cancellations")
    labels = {}
    if distinct:
        key, filter_value = key.split(":")
        filter_value = filter_value.casefold()
    total_units = metric == "cancelled_units"
    units = 0
    if metric == "cancellation" or total_units:
        key, _, country = key.partition(":")
    best = selected = None
    ties = 0
    blocks = _blocks(last)
    if metric and readonly and last >= 65536:
        blocks = _prefix_blocks(tab, next(iter(columns)), indices[0], last)
        check()
    if len(indices) != 2 + int(bool(country)):
        raise ComputerError("Cannot verify the requested spreadsheet filters.")
    country = country.casefold()
    for start, end in blocks:
        # Screen the filter column before crossing the Calc bridge for the
        # other columns. Keep checking every filter cell, including misses.
        if country:
            regions = read(indices[2], start, end)
            if any(not isinstance(region, str) for (region,) in regions):
                raise ComputerError("Unreadable Country column.")
            if not any(region.strip().casefold() == country for (region,) in regions):
                continue
        filters, groups = (read(i, start, end) for i in indices[:2])
        for number, ((value,), (group,)) in enumerate(zip(filters, groups), start + 1):
            if country and regions[number - start - 1][0].strip().casefold() != country:
                continue
            if metric:
                # Prefixes start with a letter. Numeric cells cannot match.
                if type(value) in (int, float):
                    continue
                if not isinstance(value, str):
                    raise ComputerError("Unreadable prefix column.")
                if (
                    (metric == "cancellation" or total_units)
                    and value.startswith(key)
                    and not (value[1:].isascii() and value[1:].isdecimal())
                ):
                    raise ComputerError(
                        "Cannot verify the cancellation numbering scheme."
                    )
                if not value.startswith(key):
                    continue
                if distinct:
                    if metric in (
                        "distinct_cancellations",
                        "rank_cancellations",
                    ) and not re.fullmatch("C[0-9]+", value):
                        raise ComputerError(
                            "Cannot verify the cancellation numbering scheme."
                        )
                    if not isinstance(group, str):
                        raise ComputerError("Expected a text filter column.")
                    normalized = group.strip().casefold()
                    if ranked:
                        label = group.strip()
                        if not label or not label.isprintable():
                            raise ComputerError(
                                "Missing or unreadable group on a matching row."
                            )
                        labels.setdefault(normalized, label)
                    if ranked or normalized == filter_value:
                        # Count an ID once per group, including across block boundaries.
                        counts[(labels[normalized], value) if ranked else value] += 1
                        if len(counts) > 100000:
                            raise ComputerError("Too many unique identifiers.")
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
                if total_units:
                    if candidate > 0:
                        raise ComputerError("Positive quantity on a cancellation line.")
                    counts[value] += 1
                    if len(counts) > 100000:
                        raise ComputerError("Too many unique identifiers.")
                    units -= candidate
                    continue
                if best is None or (
                    candidate > best[0]
                    if metric == "prefix_max"
                    else candidate < best[0]
                ):
                    best = (candidate, number, value)
                    ties = 1
                    selected = None
                    winners = hashlib.sha256()
                elif candidate == best[0]:
                    ties += 1
                else:
                    continue
                # Bind the ordered set while retaining just one extra row.
                winners.update(f"{number}:{len(value)}:{value}".encode())
                if 2 <= ties <= tie_rank:
                    selected = (number, value)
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
    if ranked:
        verify()
        return Counter(group for group, _ in counts), sum(counts.values())
    if distinct:
        # Sparse prefix scans skip numeric IDs. A zero alone cannot tell
        # whether the requested filter exists anywhere in the workbook.
        present = bool(counts) or any(
            isinstance(cell, str) and cell.strip().casefold() == filter_value
            for start, end in _blocks(last)
            for (cell,) in read(indices[1], start, end)
        )
        verify()
        return counts, present
    verify()
    if total_units:
        return counts, units
    if metric:
        if best is None:
            return None  # Complete scan with no matches, not a failed read.
        return (*best, ties, selected, winners.hexdigest())
    if not counts:
        raise ComputerError("No exact value matched the selected column.")
    return counts


def scan_columns(
    provider, info, name, columns, key, *, metric=None, fold_status=False, tie_rank=2
):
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
        readonly = controller.getModel().isReadonly()
        next_check = 0.0

        def check_read():
            nonlocal next_check
            # Sparse blocks can be just one cell. Bound expensive frame queries
            # while retaining cancellation and input checks before each read.
            ui.cancel.check()
            watch()
            if monotonic() >= next_check:
                check()
                next_check = monotonic() + 0.05

        result = _read(
            tab,
            columns,
            key,
            check_read if readonly else check,
            metric=metric,
            fold_status=fold_status,
            readonly=readonly,
            tie_rank=tie_rank,
        )
        if readonly and not controller.getModel().isReadonly():
            raise Refused("Spreadsheet access changed during the scan.")
        if not readonly and result != _read(
            tab,
            columns,
            key,
            check,
            metric=metric,
            fold_status=fold_status,
            tie_rank=tie_rank,
        ):
            raise Refused("The spreadsheet results changed.")
        check()
        return result

    result = provider._com(scan, timeout=25.0)
    current()
    return result
