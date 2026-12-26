# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Drive Calc's visible AutoFilter and compare the exact visible rows."""

import hashlib
import re
import time

from gaia.computer.errors import Cancelled, ComputerError, Refused, UserInterrupted
from gaia.computer.providers.windows.calc_bulk import _frame


def _row_mask(ranges, column, last):
    names = ranges.getRangeAddressesAsString().split(",")
    if len(names) != ranges.getCount():
        raise Refused("Cannot verify visible spreadsheet ranges.")
    visible = bytearray(last)
    end = 1
    for name in names:
        span = re.fullmatch(rf".+\.{column}(\d+)(?::{column}(\d+))?", name)
        if not span:
            raise Refused("Unexpected visible spreadsheet range.")
        start = int(span[1])
        stop = int(span[2] or span[1])
        if not end < start <= stop <= last + 1:
            raise Refused("Invalid visible spreadsheet range.")
        visible[start - 2 : stop - 1] = b"\1" * (stop - start + 1)
        end = stop
    return visible


_HIDDEN = "Clear existing filters and hidden rows first."


def _active_value(model, area, index):
    """Only replace one exact text criterion on this entire table."""
    tables = model.getPropertyValue("UnnamedDatabaseRanges")
    if not tables.hasByTable(area.Sheet):
        raise Refused(_HIDDEN)
    table = tables.getByTable(area.Sheet)
    bounds = table.getDataArea()
    if (
        not table.AutoFilter
        or bounds.Sheet != area.Sheet
        or bounds.StartRow != 0
        or bounds.StartColumn != 0
        or bounds.EndRow != area.EndRow
        or bounds.EndColumn != area.EndColumn
    ):
        raise Refused(_HIDDEN)
    desc = table.getFilterDescriptor()
    fields = desc.getFilterFields3()
    if (
        not desc.ContainsHeader
        or desc.IsCaseSensitive
        or desc.CopyOutputData
        or desc.SkipDuplicates
        or desc.UseRegularExpressions
        or len(fields) != 1
        or fields[0].Field != index
        or fields[0].Operator != 2  # com.sun.star.sheet.FilterOperator2.EQUAL
    ):
        raise Refused(_HIDDEN)
    values = fields[0].Values
    if len(values) != 1 or values[0].IsNumeric or not values[0].StringValue:
        raise Refused(_HIDDEN)
    return values[0].StringValue


def _filter_state(info, sheet, column, field, value, rows):
    """Identify the exact live view a short follow-up can refer to."""
    identity = (
        info.pid,
        info.hwnd,
        info.title,
        sheet,
        column,
        field.casefold(),
        value.casefold(),
    )
    digest = hashlib.blake2b(repr(identity).encode(), digest_size=16)
    digest.update(rows)
    return digest.hexdigest()


def _scan(tab, field, value, check, model, *, info=None, prior_state=None):
    cursor = tab.createCursor()
    cursor.gotoEndOfUsedArea(False)
    area = cursor.getRangeAddress()
    last = area.EndRow
    if not 1 <= last <= 1048575 or not 0 <= area.EndColumn <= 1023:
        raise Refused("Cannot identify the spreadsheet table.")
    headers = tab.getCellRangeByPosition(0, 0, area.EndColumn, 0).getDataArray()[0]
    indices = [
        i
        for i, h in enumerate(headers)
        if str(h).strip().casefold() == field.casefold()
    ]
    if len(indices) != 1 or indices[0] >= 26:
        raise Refused("Choose a unique visible column in A through Z.")
    index = indices[0]
    column = chr(65 + index)
    source = tab.getCellRangeByPosition(index, 1, index, last)
    visible = _row_mask(source.queryVisibleCells(), column, last)
    name = tab.getName()
    previous = _active_value(model, area, index) if not all(visible) else None
    if prior_state is not None and (
        not previous
        or _filter_state(info, name, column, field, previous, visible) != prior_state
    ):
        raise Refused("The previous filter view changed.")
    # Search the native range instead of copying every cell over COM.
    # Include filtered-out rows or a partially correct result would pass.
    check()
    search = source.createSearchDescriptor()
    search.setSearchString(value)
    search.SearchWords = True
    search.SearchFiltered = True
    search.SearchCaseSensitive = False
    search.SearchRegularExpression = False
    search.SearchWildcard = False
    if not search.SearchFiltered or not search.SearchWords:
        raise Refused("Calc cannot verify filtered-out rows.")
    matches = source.findAll(search)
    check()
    if not matches:
        raise Refused("No matching filter value.")
    expected = _row_mask(matches, column, last)
    if not 0 < sum(expected) < last:
        raise Refused("Choose an exact text value that narrows the table.")
    if previous:
        if previous.casefold() != value.casefold():
            search.setSearchString(previous)
            prior = source.findAll(search)
            check()
            if not prior or _row_mask(prior, column, last) != visible:
                raise Refused(_HIDDEN)
        elif visible != expected:
            raise Refused(_HIDDEN)
    return name, column, expected, previous


def _header(ui, info, column, field):
    grids = ui.auto.ElementFromHandle(info.hwnd).FindAll(
        4, ui.auto.CreatePropertyCondition(ui.U.UIA_ControlTypePropertyId, 50036)
    )
    if grids.Length != 1:
        raise Refused("Choose a spreadsheet with one visible grid.")
    box = grids.GetElement(0).CurrentBoundingRectangle
    x, y = box.left + 4, box.top + 6
    for n in range(26):
        if x >= box.right:
            break
        el = ui.auto.ElementFromPoint(ui.U.tagPOINT(x, y))
        if (
            not el
            or el.CurrentProcessId != info.pid
            or el.CurrentControlType != 50029
            or el.CurrentName != chr(65 + n) + "1"
        ):
            break
        rect = el.CurrentBoundingRectangle
        if chr(65 + n) == column:
            height = rect.bottom - rect.top
            if (
                not 14 <= height <= 42
                or rect.right - rect.left < 2 * height
                or str(el.GetCurrentPropertyValue(30045)).strip().casefold()
                != field.casefold()
            ):
                break
            return rect.right - height // 2, (rect.top + rect.bottom) // 2
        x = rect.right + 3
    raise Refused("Show the header row and first column in Calc.")


def _popup(rows, value, *, replacing=False):
    rows = [
        (i, s)
        for i, s, _ in rows
        if s.get("offscreen") is False and s.get("enabled") is True
    ]

    def one(kind, name):
        found = [(i, s) for i, s in rows if i.control_type == kind and i.name == name]
        if len(found) != 1:
            raise Refused("Cannot identify the active filter popup.")
        return found[0]

    top, _ = one(50007, "Filter by Condition")
    ok, _ = one(50000, "OK")
    cancel, _ = one(50000, "Cancel")
    edits = [
        (i, s)
        for i, s in rows
        if i.control_type == 50004 and s.get("focused") and not i.is_password
    ]
    if len(edits) != 1:
        raise Refused("Filter search is not focused.")
    edit, state = edits[0]
    if not (
        top.rect[3] <= edit.rect[1] < ok.rect[1] == cancel.rect[1]
        and top.rect[0] <= edit.centre()[0] <= top.rect[2]
        and state.get("value") == value
    ):
        raise Refused("Filter search changed.")
    options = [
        (i.name, s.get("toggle"))
        for i, s in rows
        if i.control_type == 50002
        and edit.rect[0] <= i.rect[0] < edit.rect[2]
        and edit.rect[3] <= i.rect[1] < ok.rect[1]
    ]
    # Calc can keep the old mixed mark even after narrowing to one item.
    marks = [mark for name, mark in options if name == "All"]
    locks = [mark for name, mark in options if name == "Lock"]
    if locks != [0] or not (
        (marks == [2] and replacing) or (marks == [1] and (value or not replacing))
    ):
        raise Refused("Unexpected filter selection.")
    if value and [
        (name.casefold(), mark) for name, mark in options if name not in ("Lock", "All")
    ] != [(value.casefold(), 1)]:
        raise Refused("Search must select exactly one matching value.")
    return edit.centre(), ok.centre()


def filter_rows(provider, info, field, value, *, prior_state=None):
    from comtypes.client import CreateObject

    guard = provider.input_guard
    win = provider.win
    hwnd = info.hwnd
    watch = guard.watch()

    def current():
        watch()
        if provider._target_now(info.app) != info or win.foreground() != hwnd:
            raise Refused("The filter window changed.")

    def scan(ui, required=None):
        manager = CreateObject("com.sun.star.ServiceManager", dynamic=True)
        frame = _frame(manager.createInstance("com.sun.star.frame.Desktop"), hwnd)
        controller = frame.getController()
        if controller.getModel().isReadonly():
            raise Refused("Open an editable copy to filter rows.")
        tab = controller.getActiveSheet()
        # AutoFilter acts on the selection's current region. Never enable
        # it on a second table or a hand-picked range.
        selection = controller.getModel().getCurrentSelection()
        area = selection.getRangeAddress()
        if area.StartColumn != area.EndColumn or area.StartRow != area.EndRow:
            raise Refused("Select one cell inside the table.")
        region = tab.createCursorByRange(selection)
        region.collapseToCurrentRegion()
        bounds = region.getRangeAddress()
        used = tab.createCursor()
        used.gotoEndOfUsedArea(False)
        end = used.getRangeAddress()
        if (bounds.StartColumn, bounds.StartRow, bounds.EndColumn, bounds.EndRow) != (
            0,
            0,
            end.EndColumn,
            end.EndRow,
        ):
            raise Refused("Choose a single table starting at A1.")
        return _scan(
            tab,
            field,
            value,
            current,
            controller.getModel(),
            info=info,
            prior_state=required,
        )

    current()
    sheet, column, expected, previous = provider._com(
        lambda ui: scan(ui, prior_state), timeout=25
    )
    current()
    receipt = {"field": field, "visible": sum(expected), "total": len(expected)}
    receipt["filter_state"] = _filter_state(info, sheet, column, field, value, expected)
    if previous and previous.casefold() == value.casefold():
        return receipt

    def toolbar(ui):
        matches = [
            s.get("legacy_mark")
            for i, s, _ in ui.walk(hwnd, listing=True)
            if i.control_type == 50000
            and i.name == "AutoFilter"
            and s.get("enabled")
            and not s.get("offscreen")
        ]
        if len(matches) != 1 or matches[0] is None:
            raise Refused("Show the AutoFilter toolbar button.")
        return matches[0]

    def heading():
        current()
        return provider._com(lambda ui: _header(ui, info, column, field))

    point = heading()
    if not provider._com(toolbar):
        if previous:
            raise Refused(_HIDDEN)
        buttons = [
            r
            for r in provider.find("control", info.app + " AutoFilter")
            if r.name == "AutoFilter" and "click" in r.actions
        ]
        current()
        if len(buttons) != 1 or provider._com(toolbar):
            raise Refused("AutoFilter changed before the click.")
        result = provider.act(buttons[0].address, "click", {})
        watch = guard.watch()
        if not result.get("confirmed") or not provider._com(toolbar):
            raise Refused("Check the filter arrows in the header.")

    def click(xy, verify, popup=None):
        current()
        provider._pointer.show(*xy, guard.sample()[0], label="Filter")
        if verify() != xy:
            raise Refused("The filter control moved.")
        current()
        sent = win.click(*xy, hwnd, on_sent=provider._pointer.pulse, owned_list=popup)
        if sent is None:
            raise Refused("Cannot verify the filter click.")
        guard.note_click(sent)
        guard.check_since(sent)
        return guard.watch()

    watch = click(point, heading)

    def popup(text):
        current()
        return provider._com(
            lambda ui: _popup(
                ui.walk(hwnd, listing=True), text, replacing=bool(previous)
            )
        )

    def settled(text):
        for delay in (0.08, 0.14, 0.28, 0.45):
            time.sleep(delay)
            current()
            try:
                return popup(text)
            except (Cancelled, UserInterrupted):
                raise
            except ComputerError:
                # Calc can be busy while building the list. Retry only reads.
                current()
        return popup(text)

    edit, ok = settled("")

    def owner(xy):
        root = win.root(win.user32.WindowFromPoint(win.wt.POINT(*xy)))
        if (
            not root
            or win.owner(root) != hwnd
            or win.pid(root) != info.pid
            or win.class_name(root) != "SALTMPSUBFRAME"
        ):
            raise Refused("The filter popup is covered.")
        return root

    root = owner(edit)

    def focused():
        if popup("") != (edit, ok) or owner(edit) != root:
            raise Refused("The filter field changed.")
        current()

    win.type_query(hwnd, focused, value)
    watch = guard.watch()
    if settled(value) != (edit, ok) or owner(ok) != root:
        raise Refused("The matching filter option changed.")
    watch = click(ok, lambda: popup(value)[1], root)
    time.sleep(0.2)
    current()
    try:
        name, col, mask, active = provider._com(scan, timeout=25)
    except UserInterrupted:
        raise
    except Refused as exc:
        # A preflight refusal promises no change. After OK the state is uncertain.
        raise Refused("Cannot verify the sheet after applying the filter.") from exc
    if (
        (name, col, mask) != (sheet, column, expected)
        or not active
        or active.casefold() != value.casefold()
    ):
        raise Refused("Filtered rows did not match the requested column.")
    current()
    return receipt
