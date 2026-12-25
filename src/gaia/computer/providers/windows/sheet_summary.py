# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Verify integer extrema and grouped totals in the active Calc sheet."""

import re
import time
from decimal import Decimal, localcontext

from gaia.computer.errors import ComputerError, Refused

from . import spreadsheet as sheet
from . import visual


def _value(ui, element):
    pattern = element.GetCurrentPattern(10002)
    if pattern:
        return pattern.QueryInterface(ui.U.IUIAutomationValuePattern).CurrentValue
    return None


def _row(provider, info, selection, row, columns=None):
    """Read only visible named cells in the highlighted row of this window."""
    image, origin, _, (top, bottom, left, _) = selection
    y = origin[1] + (top + bottom) // 2

    def read(ui):
        x = origin[0] + left + 5
        result = {}
        for _ in range(32):
            if x >= origin[0] + image.width - 8:
                break
            el = ui.auto.ElementFromPoint(ui.U.tagPOINT(x, y))
            match = re.fullmatch(r"([A-Z]{1,3})" + row, el.CurrentName or "")
            if (
                el.CurrentProcessId != info.pid
                or el.CurrentControlType != 50029
                or not match
            ):
                break
            col = match[1]
            if columns is None or col in columns:
                result[col] = _value(ui, el)
                if columns and len(result) == len(columns):
                    break
            edge = el.CurrentBoundingRectangle.right
            if edge <= x:
                break
            x = edge + 3
        return result

    check = provider.input_guard.watch()
    result = provider._com(read)
    check()
    if provider._target_now(info.app) != info or provider.win.foreground() != info.hwnd:
        raise Refused("The spreadsheet lost focus.")
    return result


def _panel(provider, info, selection):
    image, origin, rect, _ = selection
    x = origin[0] + image.width * 5 // 6
    y = origin[1] + image.height - (rect[3] - rect[1]) - 5

    def locate(ui):
        el = ui.auto.ElementFromPoint(ui.U.tagPOINT(x, y))
        if (
            el.CurrentProcessId != info.pid
            or el.CurrentControlType != 50020
            or ui.auto.RawViewWalker.GetParentElement(el).CurrentControlType != 50017
        ):
            raise Refused("Calc's status bar is not visible.")
        box = el.CurrentBoundingRectangle
        return box.left, box.top, box.right, box.bottom

    return provider._com(locate)


def _text(provider, info, panel, scale):
    from PIL import ImageOps

    frame, (x, y), owner = provider._capture_window(info)
    owner()
    l, t, r, b = panel
    strip = frame.crop((l - x, t - y, r - x, b - y)).convert("L")
    if strip.getpixel((2, 2)) < 128:
        strip = ImageOps.invert(strip)
    zoom = strip.resize((strip.width * scale, strip.height * scale))
    lines, _ = visual._lines(ImageOps.expand(zoom, 16, 255).convert("RGB"))
    return " ".join(word for line in lines for word, _ in line)


def _parse(text, label):
    match = re.findall(r"\b" + label + r":\s*(-?[0-9]{1,10})(?=;|\s*$)", text)
    if len(match) != 1:
        raise ComputerError("Could not verify an integer in the Calc status bar.")
    return match[0]


def _option(provider, info, panel, name, *, restoring=False):
    win, guard = provider.win, provider.input_guard
    l, t, r, b = panel
    x, y = (l + r) // 2, (t + b) // 2
    marker, check = guard.checkpoint()

    def current():
        check()
        if provider._target_now(info.app) != info or win.foreground() != info.hwnd:
            raise Refused("The spreadsheet lost focus.")

    provider._pointer.show(x, y, marker, label="Summary")
    current()
    sent = win.click(
        x, y, info.hwnd, on_sent=provider._pointer.pulse, context_menu=True
    )
    if sent is None:
        raise Refused("Cannot verify the status bar click.")
    guard.note_click(sent)
    check = lambda: guard.check_since(sent)
    time.sleep(0.18)

    def menu(ui):
        el = ui.auto.ElementFromPoint(ui.U.tagPOINT(x + 12, y - 2 * (b - t)))
        parent = ui.auto.RawViewWalker.GetParentElement(el)
        child = ui.auto.RawViewWalker.GetFirstChildElement(parent)
        entries = {}
        for _ in range(10):
            if not child:
                break
            if child.CurrentName in entries:
                raise Refused("Duplicate statistics menu entry.")
            if child.CurrentProcessId != info.pid or child.CurrentControlType != 50025:
                raise Refused("Calc's statistics menu could not be verified.")
            state = (
                child.GetCurrentPattern(10018)
                .QueryInterface(ui.U.IUIAutomationLegacyIAccessiblePattern)
                .CurrentState
            )
            box = child.CurrentBoundingRectangle
            entries[child.CurrentName] = (
                (box.left + box.right) // 2,
                (box.top + box.bottom) // 2,
                bool(state & 16),
            )
            child = ui.auto.RawViewWalker.GetNextSiblingElement(child)
        if set(entries) != {
            "Average",
            "CountA",
            "Count",
            "Maximum",
            "Minimum",
            "Sum",
            "Selection count",
            "None",
        }:
            raise Refused("Calc's statistics menu changed.")
        return entries[name]

    current()
    a, d, enabled = provider._com(menu)
    root = win.root(win.user32.WindowFromPoint(win.wt.POINT(a, d)))
    target = provider._window_info(root)
    if (
        target.pid != info.pid
        or target.class_name != "SALTMPSUBFRAME"
        or enabled != restoring
    ):
        raise Refused("Cannot confirm the Calc summary setting.")
    provider._pointer.show(a, d, sent, label="Restore" if restoring else name)
    if provider._com(menu) != (a, d, enabled):
        raise Refused("The menu changed.")
    current()
    release = win.click(
        a,
        d,
        root,
        activate_toggle=(info.hwnd, info.pid),
        on_sent=provider._pointer.pulse,
    )
    if release is None:
        raise Refused("Could not verify the summary selection.")
    guard.note_click(release)
    time.sleep(0.2)
    guard.check_since(release)


def _extreme(provider, info, selection, name):
    panel = _panel(provider, info, selection)
    label = name[:3]
    before = _text(provider, info, panel, 2)
    if not re.search(r"\b(?:Average|Sum|Count|Min|Max)\b", before):
        raise ComputerError("No numeric selection summary was visible.")
    change = not re.search(r"\b" + label + r":", before)
    if change:
        _option(provider, info, panel, name)
    check = provider.input_guard.watch()
    try:
        values = {
            _parse(
                _text(provider, info, _panel(provider, info, selection), scale), label
            )
            for scale in (2, 3)
        }
        check()
        if len(values) != 1:
            raise ComputerError("The two readings disagree.")
        return values.pop()
    finally:
        if change:
            check()
            _option(
                provider, info, _panel(provider, info, selection), name, restoring=True
            )
            if _text(provider, info, _panel(provider, info, selection), 2) != before:
                raise ComputerError(
                    "Check the Calc status bar. Its original summary could not be verified."
                )


def summarize(provider, info, metric, field):
    header = sheet._jump(provider, info, "A1", reselect=True)
    labels = _row(provider, info, header, "1")
    columns = [
        col for col, v in labels.items() if v and v.casefold() == field.casefold()
    ]
    if len(columns) != 1:
        raise ComputerError("Cannot identify one matching column heading.")
    column = columns[0]
    name = "Maximum" if metric == "max" else "Minimum"
    selection = sheet._jump(provider, info, column + "2:" + column + "1048576")
    value = _extreme(provider, info, selection, name)
    if metric == "return" and int(value) >= 0:
        raise ComputerError("No negative quantity was verified.")
    sheet._jump(provider, info, "A1", reselect=True)
    found, rows = sheet._find_rows(provider, info, value, target_column=column)
    if found != column:
        raise ComputerError("The value is in a different column.")
    if len(rows) > 1:
        return f"{name} {field} {value} occurs {len(rows)} times. First matches in rows {', '.join(rows[:10])}."
    row = rows[0]
    selected = sheet._jump(provider, info, "A" + row, reselect=True)
    cols = {
        k
        for k, v in labels.items()
        if v and metric == "return" and v.lower() in ("invoiceno", "description")
    }
    values = _row(provider, info, selected, row, cols | {column})
    if values.get(column) != value:
        raise ComputerError("The selected row disagrees with the column summary.")
    if metric == "return" and {labels[k].lower() for k in cols if values.get(k)} != {
        "description",
        "invoiceno",
    }:
        return f"Row {row} — lowest quantity {value}. I couldn't verify both invoice and description."
    context = [f"{labels[k]} {v}" for k, v in values.items() if k != column and v]
    summary = f"Row {row} — {name.lower()} {field} {value}."
    if metric == "return":
        summary += " The quantity alone does not confirm a return."
    return " ".join([summary] + [part + "." for part in context])


def _read_group(provider, info, selection, rows, columns):
    """Batch point reads for one viewport. Recheck both addresses on every row."""
    frame, (x, y), _, (top, bottom, left, _) = selection
    check = provider.input_guard.watch()

    def read(ui):
        u = ui.U
        req = ui.auto.CreateCacheRequest()
        for prop in (
            u.UIA_ProcessIdPropertyId,
            u.UIA_NamePropertyId,
            u.UIA_ControlTypePropertyId,
            u.UIA_BoundingRectanglePropertyId,
            u.UIA_ValueValuePropertyId,
        ):
            req.AddProperty(prop)

        def cell(px, py):
            el = ui.auto.ElementFromPointBuildCache(u.tagPOINT(px, py), req)
            get = el.GetCachedPropertyValue
            if (
                get(u.UIA_ProcessIdPropertyId) != info.pid
                or get(u.UIA_ControlTypePropertyId) != 50029
            ):
                return None
            box = get(u.UIA_BoundingRectanglePropertyId)
            return get(u.UIA_NamePropertyId), get(u.UIA_ValueValuePropertyId), box

        py = y + (top + bottom) // 2
        px = x + left + 5
        points = {}
        for _ in range(32):
            if px >= x + frame.width or len(points) == len(columns):
                break
            found = cell(px, py)
            if not found:
                break
            name, _, box = found
            match = re.fullmatch(r"([A-Z]{1,3})" + rows[0], name or "")
            if not match:
                break
            if match[1] in columns:
                points[match[1]] = px
            px = round(box[0] + box[2]) + 3
        if points.keys() != columns:
            return []
        result = []
        for row in rows:
            check()
            ui.cancel.check()
            if py >= y + frame.height:
                break
            values = {}
            edges = set()
            for col, px in points.items():
                found = cell(px, py)
                if not found or found[0] != col + row:
                    return result
                values[col] = found[1]
                edges.add(round(found[2][1] + found[2][3]))
            if len(edges) != 1 or min(edges) <= py:
                return result
            result.append(values)
            py = edges.pop() + 3
        return result

    result = provider._com(read)
    check()
    if provider._target_now(info.app) != info or provider.win.foreground() != info.hwnd:
        raise Refused("The spreadsheet lost focus.")
    return result


def _cell_at(info, interface, point):
    """Hit test in screen coordinates. Never accept a different window's grid."""
    import ctypes
    from ctypes import POINTER, wintypes

    from comtypes.automation import VARIANT

    # A window capture can show an unobscured grid while a floating window
    # owns this screen point. Do not ask the overlay for an accessible object.
    unavailable = "I couldn't verify the cell on screen. Make sure the sheet is visible and try again."
    user = ctypes.windll.user32
    hit = user.WindowFromPoint(point)
    root = user.GetAncestor(hit, 2) if hit else None  # GA_ROOT
    if not root:
        raise Refused(unavailable)
    if root != info.hwnd:
        raise Refused(
            "Another window is covering part of the sheet. Move it aside and try again."
        )

    # The point can change owners during the cross-process accessibility call.
    ole = ctypes.windll.oleacc
    anchor = POINTER(interface)()
    window = wintypes.HWND()
    child = VARIANT()
    if (
        ole.AccessibleObjectFromPoint(point, ctypes.byref(anchor), ctypes.byref(child))
        or not anchor
        or ole.WindowFromAccessibleObject(anchor, ctypes.byref(window))
        or not window.value
        or user.GetAncestor(window, 2) != info.hwnd
    ):
        raise Refused(unavailable)
    return anchor


def _calc_table(info, selection, first, sheet_name):
    """Bind Calc's IAccessible2 sheet to the visible first cell in this window."""
    from ctypes import POINTER, c_long, wintypes

    import comtypes.client
    from comtypes import COMMETHOD, GUID, HRESULT, IServiceProvider, IUnknown

    # Only the first method of the interface is used. Its row and column
    # indices are independent, unlike a flattened 32-bit MSAA child number.
    # https://github.com/LinuxA11y/IAccessible2/blob/master/api/AccessibleTable2.idl
    class Table(IUnknown):
        _iid_ = GUID("{6167f295-06f0-4cdd-a1fa-02e25153d869}")
        _methods_ = [
            COMMETHOD(
                [],
                HRESULT,
                "cellAt",
                (["in"], c_long, "row"),
                (["in"], c_long, "column"),
                (["out", "retval"], POINTER(POINTER(IUnknown)), "cell"),
            )
        ]

    _, (x, y), _, (top, bottom, left, _) = selection
    point = wintypes.POINT(x + left + 5, y + (top + bottom) // 2)
    interface = comtypes.client.GetModule("oleacc.dll").IAccessible
    anchor = _cell_at(info, interface, point)
    if anchor.accRole[0] != 29 or anchor.accName[0] != "A" + first:
        raise Refused("The selected spreadsheet cell changed.")
    parent = anchor.accParent
    if not parent:
        raise Refused("The selected cell has no spreadsheet parent.")
    parent = parent.QueryInterface(interface)
    if sheet_name is None:
        title = parent.accName[0] or ""
        if parent.accRole[0] != 24 or not title.startswith("Sheet ") or not title[6:]:
            raise Refused("Cannot identify the selected sheet.")
        return title[6:]
    if parent.accRole[0] != 24 or parent.accName[0] != "Sheet " + sheet_name:
        raise Refused("The spreadsheet tab changed.")
    table = parent.QueryInterface(IServiceProvider).QueryService(interface._iid_, Table)

    def read(col, row):
        index = 0
        for letter in col:
            index = index * 26 + ord(letter) - 64
        item = table.cellAt(int(row) - 1, index - 1)
        if not item:
            raise ComputerError("Cannot read a matching spreadsheet cell.")
        cell = item.QueryInterface(interface)
        if cell.accName[0] != col + row or cell.accRole[0] != 29:
            raise Refused("The spreadsheet address changed.")
        return cell.accValue[0]

    return read


def _table_rows(provider, info, selection, rows, columns, sheet_name):
    check = provider.input_guard.watch()

    def current():
        check()
        if (
            provider.win.foreground() != info.hwnd
            or provider._target_now(info.app) != info
        ):
            raise Refused("The spreadsheet lost focus.")

    def read(ui):
        current()
        cell = _calc_table(info, selection, rows[0], sheet_name)

        def verify_headings():
            if any(cell(col, "1") != label for col, label in columns.items()):
                raise Refused("The spreadsheet headings changed.")

        verify_headings()
        values = []
        for n, row in enumerate(rows):
            if n % 16 == 0:
                ui.cancel.check()
                current()
            values.append({col: cell(col, row) for col in columns})
        verify_headings()
        return values

    result = provider._com(read)
    current()
    return result


def _record_identifier(labels, term):
    """Resolve a spoken record noun only when its identifier is unambiguous."""
    names = {
        term + suffix for suffix in ("id", "identifier", "key", "number", "no", "code")
    }
    names.update({"id", "uniqueid", "uniquekey"})
    matches = [
        col
        for col, label in labels.items()
        if label and re.sub(r"[ _-]", "", label.casefold()) in names
    ]
    if len(matches) != 1:
        raise ComputerError("Specify the exact identifier column for this record.")
    return matches[0]


def _matching_fields(
    provider, info, names, key, *, bulk=False, fold_status=False, allow_type=False
):
    """Bind visible headings to a verified search on the same Calc tab."""
    if not 2 <= len(names) <= 5 or len(set(names)) != len(names):
        raise Refused("Specify distinct spreadsheet headings.")
    header = sheet._jump(provider, info, "A1", reselect=True)
    labels = _row(provider, info, header, "1")
    columns = {}
    for name in names:
        matches = [
            c for c, label in labels.items() if label and label.casefold() == name
        ]
        if allow_type and not columns and name.endswith(" identifier"):
            matches = [_record_identifier(labels, name.split()[0])]
        # Only shorten a uniquely named category for a displayed value.
        # Keep identifiers and aggregate inputs exact.
        if allow_type and columns and " " in name and not matches:
            matches = [_named_column(labels, name)]
        if allow_type and columns and not matches:
            related = [
                c
                for c, label in labels.items()
                if label and label.casefold().startswith((name + "_", name + " "))
            ]
            if len(related) == 1 and labels[related[0]].casefold() in {
                name + "_type",
                name + " type",
            }:
                matches = related
        if len(matches) != 1 or matches[0] in columns:
            raise ComputerError("Cannot identify distinct column headings.")
        columns[matches[0]] = labels[matches[0]]
    identifier = next(iter(columns))
    if bulk:
        from .calc_bulk import exposes_window

        # Find All can take seconds to build a truncated results dialog.
        # The scanner rechecks the handle, tab and headings before reading.
        if exposes_window(provider, info.hwnd):
            tab = provider._com(lambda ui: _calc_table(info, header, "1", None))
            return columns, identifier, None, tab
    _, rows, tab = sheet._find_rows(
        provider,
        info,
        key,
        target_column=identifier,
        include_sheet=True,
        bulk=bulk,
        fold_status=fold_status,
    )
    return columns, identifier, rows, tab


def _invoice_set(info, tab, key, counts):
    """Bind invoice identities and line counts, independent of row order."""
    import hashlib
    import json

    identity = [info.pid, info.hwnd, info.title, tab, key, sorted(counts.items())]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:32]


def _rank_groups(counts, lines, field, term, key, metric):
    prefix, limit = key.split(":")
    scope = (
        "Distinct cancelled invoices by country (assuming C-prefixed invoices)"
        if metric == "rank_cancellations"
        else f"Distinct {term} starting with {prefix} by {field}"
    )
    if not counts:
        return f"{scope}. No matching rows."
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))
    top = ordered[: int(limit)]
    tied = len(ordered) > len(top) and ordered[len(top)][1] == top[-1][1]
    entries = ", ".join(f"{group} ({count:,})" for group, count in top)
    note = " More groups tied at the cutoff." if tied else ""
    return f"{scope}: {entries}. {lines:,} matching rows across {len(counts):,} groups.{note}"


def prefix_extreme(
    provider, info, metric, fields, key, *, tie_id=None, invoice_set=None
):
    """Rank only matching records, then navigate to and verify the first winner."""
    from .calc_bulk import scan_columns

    field, term = fields.split(",")
    header = sheet._jump(provider, info, "A1", reselect=True)
    labels = _row(provider, info, header, "1")
    columns = {}
    country = (
        key.partition(":")[2] if metric in ("cancellation", "cancelled_units") else ""
    )
    names = (term, field, "Country") if country else (term, field)
    for name in names:
        matches = [
            c for c, v in labels.items() if v and v.casefold() == name.casefold()
        ]
        if len(matches) != 1 or matches[0] in columns:
            raise ComputerError("Cannot identify distinct column headings.")
        columns[matches[0]] = labels[matches[0]]
    identifier, amount, *region = columns
    tab = provider._com(lambda ui: _calc_table(info, header, "1", None))
    # A receipt encodes the last verified ordinal, never a cell address.
    previous = int(tie_id[:6], 16) if tie_id else 0
    rank = previous + 1
    result = scan_columns(
        provider, info, tab, columns, key, metric=metric, tie_rank=rank
    )
    if metric in ("rank_distinct", "rank_cancellations"):
        return _rank_groups(*result, field, term, key, metric)
    if metric == "cancelled_units":
        counts, units = result
        current = _invoice_set(info, tab, key, counts)
        if invoice_set is not None and current != invoice_set:
            raise Refused("The invoice set changed.")
        if not counts:
            return f"No C-prefixed invoices found for {country} in the active sheet."
        return {
            "invoice_set": current,
            "invoice_count": len(counts),
            "observation": (
                f"Assuming C-prefixed invoices are cancellations, {country} had {units:,} "
                f"cancelled units across {len(counts):,} invoices ({sum(counts.values()):,} lines)."
            ),
        }
    if metric in ("prefix_distinct", "distinct_cancellations"):
        prefix, target = key.split(":")
        counts, present = result
        if not present:
            return f"No rows in the active sheet have “{target}” in {field}."
        if metric == "distinct_cancellations":
            return {
                "invoice_set": _invoice_set(info, tab, key, counts),
                "invoice_count": len(counts),
                "observation": (
                    f"Assuming C-prefixed invoices are cancellations, I found {len(counts)} "
                    f"distinct cancelled invoices for {target} across {sum(counts.values())} matching rows."
                ),
            }
        if not counts:
            return f"I found “{target}” in {field}, but no {term} starting with “{prefix}” for that group."
        return (
            f"{len(counts)} distinct {term} values across {sum(counts.values())} matching rows "
            f"in the active sheet ({term} starts with “{prefix}”, {field} is “{target}”)."
        )
    if result is None:
        if tie_id is not None:
            raise Refused("The tied rows changed.")
        if country:
            return f"No C-prefixed invoices found for {country} in the active sheet."
        return f"No rows in the active sheet have {term} starting with “{key}”."
    value, number, code, ties, selected_tie, winners = result
    fingerprint = None
    if ties >= 2:
        import hashlib
        import json

        identity = [
            info.pid,
            info.hwnd,
            info.title,
            tab,
            columns,
            metric,
            key,
            value,
            ties,
            winners,
        ]
        fingerprint = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:26]
    if tie_id is not None:
        if not 1 <= previous <= ties or not selected_tie or tie_id[6:] != fingerprint:
            raise Refused("The tied rows changed.")
        number, code = selected_tie
    row = str(number)
    selected = sheet._jump(provider, info, "A" + row, reselect=True)
    description = [c for c, v in labels.items() if v and v.lower() == "description"]
    if metric == "cancellation" and len(description) == 1:
        columns[description[0]] = labels[description[0]]
    record = _table_rows(provider, info, selected, [row], columns, tab)[0]
    if country and record[region[0]].strip().casefold() != country.casefold():
        raise Refused("The highlighted country disagrees with the scan.")
    if record[identifier] != code or record[amount] != str(value):
        raise Refused("The highlighted row disagrees with the scan.")
    if metric == "cancellation":
        if value >= 0:
            return "I couldn't verify a negative quantity on a C-numbered invoice."
        scope = f" for {country}" if country else ""
        if tie_id:
            result = f"Match {rank} of {ties} · row {row}, {code} · {abs(value)} units."
        else:
            result = f"Assuming C-prefixed invoices are cancellations, the largest single line{scope} is {abs(value)} units (row {row}, {code}, Quantity {value})."
        if len(description) == 1 and record.get(description[0]):
            result += " " + record[description[0]].rstrip().rstrip(".") + "."
    else:
        kind = "Maximum" if metric == "prefix_max" else "Minimum"
        result = f"{kind} {field} is {value} for {term} starting with “{key}” (row {row}, {code})."
    if fingerprint:
        if rank > ties:
            return {
                "observation": f"That was the last of {ties} tied rows. Row {row} is still selected.",
                "selected_tie": tie_id,
            }
        if rank == 1:
            result += f" Showing the first of {ties} tied rows."
        elif metric != "cancellation":
            result = f"Match {rank} of {ties} · {result}"
        receipt = {"observation": result, "tie_id": f"{rank:06x}{fingerprint}"}
        if tie_id:
            receipt["selected_tie"] = tie_id
        return receipt
    return result


def _window_blanks(provider, info, columns, tab):
    """Use the visible Calc sheet when a separate profile owns its UNO desktop."""
    from .calc_bulk import count_blanks

    def scan():
        guard = provider.input_guard
        sheet._calc_shortcut(provider, info, guard.watch(), 0x23)
        guard.note_click(guard.sample()[0])
        check = guard.watch()
        end = None
        for delay in (0.12, 0.12, 0.25, 0.4):
            time.sleep(delay)
            check()
            if (
                provider.win.foreground() != info.hwnd
                or provider._target_now(info.app) != info
            ):
                raise Refused("The spreadsheet lost focus.")
            name = provider._com(lambda ui: sheet._address(ui, info.hwnd)[0].name)
            if name == end and name != "A1":
                break
            end = name
        else:
            raise ComputerError("Cannot verify the last used spreadsheet row.")
        check()
        header = sheet._jump(provider, info, "A1", reselect=True)
        match = re.fullmatch(r"[A-Z]{1,3}([1-9][0-9]{0,6})", end)
        if not match or int(match[1]) < 2:
            raise ComputerError("Cannot verify the last used spreadsheet row.")
        last = int(match[1])
        # One cross-process call per cell. Do not treat a partial scan as a total.
        if last > 513:
            raise Refused("Calc automation cannot identify this workbook window.")
        rows = [str(n) for n in range(1, last + 1)]
        values = _table_rows(provider, info, header, rows, columns, tab)
        if len(values) != last:
            raise ComputerError("Incomplete spreadsheet results.")

        def read(column, start, end):
            # Calc exposes a null BSTR for an empty, address-verified IA2 cell.
            # A missing cell or mismatched address already failed in _calc_table.
            return [
                ("" if record[column] is None else record[column],)
                for record in values[start : end + 1]
            ]

        return count_blanks(list(columns), last - 1, read)

    result = scan()
    if not info.title.endswith(" (read-only) — LibreOffice Calc") and result != scan():
        raise Refused("The spreadsheet results changed.")
    return result


def _named_column(labels, name):
    """Prefer literal headings, then spoken versions of underscored names."""
    term = name.casefold()
    matches = [
        col for col, label in labels.items() if label and label.casefold() == term
    ]
    if not matches and " " in term:
        matches = [
            col
            for col, label in labels.items()
            if label and label.casefold().replace("_", " ") == term
        ]
    if not matches and term in {
        "invoice",
        "order",
        "record",
        "ticket",
        "product",
        "customer",
        "sku",
        "id",
    }:
        matches = [
            col for col, label in labels.items() if sheet._identifier_label(label, term)
        ]
    if len(matches) != 1:
        raise ComputerError("Cannot identify a unique column heading.")
    return matches[0]


def _requested_columns(labels, names):
    columns = {}
    for name in names:
        col = _named_column(labels, name)
        if col in columns:
            raise Refused("Specify distinct spreadsheet headings.")
        columns[col] = labels[col]
    return columns


def _field_values(columns, values, *, sentence=False):
    parts = []
    for col, label in columns.items():
        value = values[col]
        if value is None or (isinstance(value, str) and not value.strip()):
            parts.append(
                f"{label} is blank" + ("." if sentence and len(columns) == 1 else "")
            )
        elif isinstance(value, str) and value.isprintable() and len(value) <= 300:
            parts.append(f"{label} is {value}")
        else:
            raise ComputerError("Cannot verify the requested cell value.")
    if len(" · ".join(parts)) > 400:
        raise ComputerError("The row is too long. Ask for fewer columns.")
    return parts


def _visible_table(info, selection, *, ui=None):
    """Bind the selection and each visible heading to the same live worksheet."""
    from ctypes import wintypes

    import comtypes.client

    _, (x, y), _, (top, bottom, left, right) = selection
    interface = comtypes.client.GetModule("oleacc.dll").IAccessible

    def at(cx, cy):
        return _cell_at(info, interface, wintypes.POINT(x + cx, y + cy))

    anchor = at((left + right) // 2, (top + bottom) // 2)
    # Some windows expose only their client area. This capability probe
    # precedes the read. A changed cell or an access error always stops it.
    if anchor.accRole[0] == 10 and anchor.accName[0] == info.title:
        return None
    address = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,6})", anchor.accName[0] or "")
    if not address:
        raise Refused("Select one spreadsheet cell.")

    def tab(cell):
        # Exclude unavailable, invisible, offscreen and protected cells.
        # https://learn.microsoft.com/windows/win32/winauto/object-state-constants
        if cell.accRole[0] != 29 or cell.accState[0] & (
            0x1 | 0x8000 | 0x10000 | 0x20000000
        ):
            raise Refused("The requested field is not visible in the selected row.")
        parent = cell.accParent
        if not parent:
            raise Refused("The selected spreadsheet cell changed.")
        parent = parent.QueryInterface(interface)
        title = parent.accName[0] or ""
        if parent.accRole[0] != 24 or not title.startswith("Sheet ") or not title[6:]:
            raise Refused("Cannot identify the selected sheet.")
        return title

    title = tab(anchor)
    state = anchor.accState[0]
    if not state & (0x2 | 0x4):  # SELECTED or FOCUSED
        # Calc can leave focus on the window after activation. Only for a
        # single-cell read, corroborate the visible selection border and hit
        # with Calc's own name box. A range, stale box or missing field fails.
        required = 0x100000 | 0x200000  # FOCUSABLE and SELECTABLE
        if ui is None or state & required != required:
            raise Refused("The selected spreadsheet cell changed.")
        ui.cancel.check()
        field, _ = sheet._address(ui, info.hwnd)
        if field.name != address[0]:
            raise Refused("The selected spreadsheet cell changed.")

    def read(cx, cy, row):
        cell = at(cx, cy)
        if tab(cell) != title:
            raise Refused("The spreadsheet tab changed.")
        name = re.fullmatch(r"([A-Z]{1,3})" + row, cell.accName[0] or "")
        if not name:
            raise Refused("The spreadsheet address changed.")
        return name[1], cell.accValue[0]

    return title, address[1], address[2], read


def _cell_facts(provider, info, frame, origin, recapture, *, include_formula=True):
    """Verify address and value twice, with the formula between if requested."""
    from . import grid_ocr

    def read(image, height):
        bars = sheet._formula_boxes(image)
        if len(bars) != 1:
            raise Refused("Cannot identify a unique spreadsheet address field.")
        bar = bars[0]
        bounds = sheet._selected(image, bar[3] + 4, check_lower_edge=True)
        top, bottom, left, right = bounds

        def accessible(ui):
            ui.cancel.check()
            binding = _visible_table(info, (image, origin, bar, bounds), ui=ui)
            if binding is None:
                return None
            tab, column, row, hit = binding
            found, value = hit((left + right) // 2, (top + bottom) // 2, row)
            if found != column:
                raise Refused("The spreadsheet address changed.")
            return tab, column, row, value

        result = provider._com(accessible)
        source = "Windows accessibility"
        if result is None:
            source = "Windows OCR"
            # Only the name, row and cell itself. Adjacent text often touches
            # the amount, so keep the selection border outside the OCR tile.
            boxes = grid_ocr.cell_boxes(image, bar, bounds)
            row, column, value = grid_ocr.read_cell(image, boxes, height)
            result = (None, column.upper(), row, value)
        tab, column, row, value = result
        if not (
            re.fullmatch(r"[A-Z]{1,3}", column)
            and re.fullmatch(r"[1-9][0-9]{0,6}", row)
            and isinstance(value, str)
            and value.strip()
            and value.isprintable()
            and len(value) <= 300
            and not value.lstrip().startswith("=")
            and not re.fullmatch(r"#+", value.strip())
        ):
            raise Refused("Cannot verify the selected cell's address and value.")
        return bounds, tab, column + row, value, source

    first = read(frame, 27)

    def final_frame():
        fresh = recapture()
        if fresh.size != frame.size or first != read(fresh, 34):
            raise Refused("The selected cell changed while I was reading it.")
        return fresh

    if include_formula:
        formula = sheet.selected_formula(frame, final_frame)
    else:
        final_frame()
        formula = None
    _, _, address, value, source = first
    return address, formula, value, source


def selected_cell(provider, info, frame, origin, recapture):
    address, formula, value, _ = _cell_facts(provider, info, frame, origin, recapture)
    return f"{address} · Formula {formula} · Value {value}", "Windows OCR"


def _number(value):
    # A period with a three-digit tail may also be a grouping separator.
    # Do not silently choose a locale, a currency or a percentage convention.
    text = value.strip().replace("−", "-")
    if not re.fullmatch(
        r"[+-]?(?:0|[1-9][0-9]{0,14})(?:\.[0-9]{1,8})?", text
    ) or re.fullmatch(r"[+-]?[1-9][0-9]{0,2}\.[0-9]{3}", text):
        raise Refused("Both selected cells must show unambiguous numbers.")
    return Decimal(text)


def compare_selections(provider, titles, mode):
    """Compare two exact Calc windows and report results in request order."""
    if (
        not isinstance(titles, list)
        or len(titles) != 2
        or not all(
            isinstance(t, str)
            and re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9 _-]{0,55}(?:\.(?:xlsx?|ods))?",
                t,
                re.I | re.ASCII,
            )
            for t in titles
        )
        or ("." in titles[0]) != ("." in titles[1])
        or titles[0].casefold() == titles[1].casefold()
        or mode not in ("values", "formulas")
        or not provider.input_guard
        or not provider._visible("scalc")
        or "scalc" in provider.window_targets
    ):
        raise Refused("Choose two different open Calc workbooks.")
    check = provider.input_guard.watch()
    stems = titles if "." not in titles[0] else None
    if stems:
        titles = provider.workbook_names(stems)
    windows = [provider.document_window(t) for t in titles]
    if (
        any(w.app != "scalc" or not w.hwnd or not w.pid for w in windows)
        or windows[0].hwnd == windows[1].hwnd
    ):
        raise Refused("Choose two different open Calc workbooks.")

    def verify():
        check()
        if (
            not provider._visible("scalc")
            or (stems and provider.workbook_names(stems) != titles)
            or any(provider.document_window(t) != w for t, w in zip(titles, windows))
        ):
            raise Refused("The selected window or document changed.")
        check()

    def read(frame, origin, recapture):
        if mode == "formulas":
            return sheet.selected_formula(frame, recapture), "Windows OCR"
        address, _, value, source = _cell_facts(
            provider, window, frame, origin, recapture, include_formula=False
        )
        return (address, _number(value)), source

    # A foreground workbook can be verified immediately. Reading it first
    # saves an activation and repaint without changing the user's labels.
    second_first = provider.win.foreground() == windows[1].hwnd
    readings = []
    sources = []
    for window in reversed(windows) if second_first else windows:
        verify()
        provider.window_targets["scalc"] = window
        try:
            (result, source), check = provider._read_sheet(
                window, read, prior_input=check
            )
        finally:
            provider.window_targets.pop("scalc", None)
        readings.append(result)
        sources.append(source)
    verify()
    if second_first:
        readings.reverse()
        sources.reverse()

    if mode == "formulas":
        for text in readings:
            if (
                not isinstance(text, str)
                or not text.startswith("=")
                or not text.isprintable()
                or len(text) > 200
                or any(c in text for c in "<>[]`")
                or "://" in text
            ):
                raise Refused("I couldn't verify both formulas.")
        match = "match" if readings[0] == readings[1] else "differ"
        answer = f"The formulas {match}. " + " · ".join(
            f"{name} {text}" for name, text in zip(titles, readings)
        )
        return answer, sources, titles

    left, right = (value for _, value in readings)
    if left == right:
        head = "Both values are equal."
    else:
        larger = titles[0] if left > right else titles[1]
        with localcontext() as context:
            context.prec = 24  # 15 whole digits, up to 8 fractional digits and carry
            head = f"{larger} is higher by {abs(left - right):f}."
    return (
        head
        + " "
        + " · ".join(
            f"{name} {addr} = {value:f}"
            for name, (addr, value) in zip(titles, readings)
        ),
        sources,
        titles,
    )


def selected_row(provider, info, frame, origin, fields, recapture):
    """Read just the named fields from the highlighted row, without navigating."""
    from . import grid_ocr

    names, want_formula = fields

    def accessible(ui, selection):
        binding = _visible_table(info, selection)
        if binding is None:
            return None
        tab, col, row, cell = binding
        if row == "1":
            raise Refused("Select one cell below the headings.")
        image, _, bar, bounds = selection
        boxes, _ = grid_ocr._grid(image, bar, bounds)
        labels, centers = {}, {}
        for left, top, right, bottom in boxes[3:]:
            ui.cancel.check()
            # A solid tile has no visible heading. Avoid a cross-process
            # hit test for each unused column on a large display.
            tile = image.crop((left, top, right, bottom))
            if all(lo == hi for lo, hi in tile.getextrema()):
                continue
            x = (left + right) // 2
            key, label = cell(x, (top + bottom) // 2, "1")
            # Ink with an empty accessibility value might be a duplicate
            # heading. Only the solid-tile check above can prove a blank.
            if (
                key in centers
                or not isinstance(label, str)
                or not label.strip()
                or not label.isprintable()
                or len(label) > 80
            ):
                raise Refused("Cannot identify a unique column heading.")
            centers[key] = x
            labels[key] = label
        columns = _requested_columns(labels, names)
        values = {}
        for key in columns:
            found, value = cell(centers[key], (bounds[0] + bounds[1]) // 2, row)
            if found != key:
                raise Refused("The spreadsheet address changed.")
            values[key] = value
        return tab, col, row, columns, values

    def read(image, height):
        bars = sheet._formula_boxes(image)
        if len(bars) != 1:
            raise Refused("Cannot identify a unique spreadsheet address field.")
        bounds = sheet._selected(image, bars[0][3] + 4, check_lower_edge=True)
        selection = (image, origin, bars[0], bounds)
        result = provider._com(lambda ui: accessible(ui, selection))
        if result is None:
            visual_row = grid_ocr.visible_row(
                image, bars[0], bounds, names, height, _requested_columns
            )
            return selection[2:], "Windows OCR", None, *visual_row
        return selection[2:], "Windows accessibility", *result

    first = read(frame, 20)

    def final_frame():
        # The last capture verifies both halves of a combined question.
        fresh = recapture()
        if fresh.size != frame.size or first != read(fresh, 27):
            raise Refused("The selected row changed while I was reading it.")
        return fresh

    if want_formula:
        formula = sheet.selected_formula(frame, final_frame)
    else:
        final_frame()
        formula = None
    _, source, _, col, row, columns, values = first
    parts = _field_values(columns, values)
    if formula:
        # The formula always comes from the visible input line, including
        # when the other fields came from Calc's accessibility table.
        source = "Windows OCR"
        parts.append(f"{col}{row} contains {formula}")
    return f"Row {row} · " + " · ".join(parts), source


def read_named_cells(provider, info, header, jump, row, names):
    """Read the entire requested list from one verified row in request order."""
    labels = _row(provider, info, header, "1")
    columns = _requested_columns(labels, names)
    tab = provider._com(lambda ui: _calc_table(info, header, "1", None))
    selected = jump("A" + row)
    (values,) = _table_rows(provider, info, selected, [row], columns, tab)
    return " · ".join(_field_values(columns, values, sentence=True))


def blank_count(provider, info, field):
    """Resolve the header once, then scan the entire column in the bound tab."""
    from .calc_bulk import exposes_window, scan_columns

    header = sheet._jump(provider, info, "A1", reselect=True)
    labels = _row(provider, info, header, "1")
    columns = {}
    for name in field.split(","):
        matches = [
            c for c, v in labels.items() if v and v.casefold() == name.casefold()
        ]
        if len(matches) != 1 or matches[0] in columns:
            if columns:
                raise ComputerError("Cannot identify a unique grouping column heading.")
            raise ComputerError("Cannot identify a unique column heading.")
        columns[matches[0]] = labels[matches[0]]
    tab = provider._com(lambda ui: _calc_table(info, header, "1", None))
    if exposes_window(provider, info.hwnd):
        result = scan_columns(provider, info, tab, columns, None, metric="blank_count")
    else:
        result = _window_blanks(provider, info, columns, tab)
    missing, rows = result[:2]
    label = next(iter(columns.values()))
    if len(columns) == 2:
        groups = result[2]
        category = list(columns.values())[1]
        answer = f"Blank {label} by {category} ({missing:,} of {rows:,} rows)."
        if not groups:
            return answer + " No blanks found."
        # Keep the verified answer within the harness limit and disclose omissions.
        ordered = sorted(groups.items(), key=lambda pair: (-pair[1], pair[0]))
        for index, (name, count) in enumerate(ordered):
            entry = f" {name} ({count:,})"
            if len(answer) + len(entry) > 340:
                return (
                    answer.rstrip(",")
                    + f". Plus {len(groups) - index:,} more groups with blanks."
                )
            answer += entry + ("," if index + 1 < len(groups) else "")
        return answer + ". Other groups have zero blanks."
    return (
        f"{missing:,} of {rows:,} rows have blank {label} values "
        "(empty or whitespace only, excluding the header, through the last used row)."
    )


def most_rows(provider, info, fields, key, *, fold_status=False):
    """Rank categories by exact filtered row count, retaining ties."""
    from collections import Counter

    group, term = fields.lower().split(",")
    columns, identifier, rows, tab = _matching_fields(
        provider, info, [term, group], key, bulk=True, fold_status=fold_status
    )
    category = list(columns)[1]
    if rows is None:
        from .calc_bulk import scan_columns

        counts = scan_columns(
            provider, info, tab, columns, key, fold_status=fold_status
        )
        return _leaders(columns, counts, key)
    selected = sheet._jump(provider, info, "A" + rows[0], reselect=True)
    records = _table_rows(provider, info, selected, rows, columns, tab)
    counts = Counter()
    for record in records:
        value = record[category]
        if (
            not sheet.matches_filter(record[identifier], key, fold_status)
            or not value
            or value.strip() != value
            or not value.isprintable()
        ):
            raise ComputerError("Cannot verify every matching spreadsheet row.")
        counts[value] += 1
    if not counts or len(records) != len(rows):
        raise ComputerError("Incomplete spreadsheet results.")
    return _leaders(columns, counts, key)


def _leaders(columns, counts, key):
    identifier = next(iter(columns))
    highest = max(counts.values())
    leaders = sorted(name for name, count in counts.items() if count == highest)
    total = sum(counts.values())
    scope = (
        f"{total:,} {'row' if total == 1 else 'rows'} with {columns[identifier]} {key}"
    )
    if len(leaders) == 1:
        return f"{leaders[0]} leads with {highest:,} of {scope}."
    names = ", ".join(leaders[:-1]) + " and " + leaders[-1]
    return f"{names} tie for first with {highest:,} each out of {scope}."


def lookup_fields(provider, info, fields, key):
    """Verify an exact match and read the requested cells from the same Calc tab."""
    names = re.split(r",? and |, ", fields.lower())
    columns, identifier, rows, tab = _matching_fields(
        provider, info, names, key, allow_type=True
    )
    if len(rows) != 1:
        raise ComputerError("Several rows share this identifier.")
    row = rows[0]
    selected = sheet._jump(provider, info, "A" + row, reselect=True)
    (values,) = _table_rows(provider, info, selected, rows, columns, tab)
    if values[identifier] != key:
        raise ComputerError("Could not verify the identifier value.")
    parts = []
    for col, label in columns.items():
        value = values[col]
        # _table_rows verified the cell address. An empty accessible value
        # is distinct from a failed read, which raises before we get here.
        if value is None or (isinstance(value, str) and not value.strip()):
            parts.append(f"{label} is blank")
            continue
        if not isinstance(value, str) or not value.isprintable():
            raise ComputerError("Cannot verify every requested field.")
        parts.append(f"{label} {value}")
    return f"Row {row} \u2014 " + ", ".join(parts) + "."


def reconcile(provider, info, fields, key):
    """Sum a named integer field for all exact matches of a literal key."""
    field, term = fields.lower().split(",")
    header = sheet._jump(provider, info, "A1", reselect=True)
    labels = _row(provider, info, header, "1")
    measures = [c for c, v in labels.items() if v and v.casefold() == field]
    identifiers = [c for c, v in labels.items() if sheet._identifier_label(v, term)]
    if len(measures) != 1 or len(identifiers) != 1 or measures == identifiers:
        raise ComputerError("Cannot identify distinct column headings.")
    measure, identifier = measures[0], identifiers[0]
    _, rows, sheet_name = sheet._find_rows(
        provider, info, key, target_column=identifier, include_sheet=True
    )
    remaining = sorted(rows, key=int)
    quantities = []
    # Avoid hundreds of address jumps for sparse matches. Never report a partial sum.
    scattered = sum(int(b) != int(a) + 1 for a, b in zip(remaining, remaining[1:])) >= 3
    max_pages = 12
    while remaining:
        if not max_pages:
            raise ComputerError("Too many separated matches.")
        max_pages -= 1
        selected = sheet._jump(provider, info, "A" + remaining[0], reselect=True)
        if scattered or len(remaining) > 128 or not max_pages:
            group = _table_rows(
                provider,
                info,
                selected,
                remaining,
                {measure: labels[measure], identifier: labels[identifier]},
                sheet_name,
            )
        else:
            group = _read_group(
                provider, info, selected, remaining, {measure, identifier}
            )
        if not group or len(group) > len(remaining):
            raise ComputerError("Could not verify all matching cells.")
        for values in group:
            raw = values[measure]
            if (
                values[identifier] != key
                or not isinstance(raw, str)
                or not re.fullmatch(r"-?[0-9]{1,15}", raw)
            ):
                raise ComputerError(
                    "Cannot verify the identifier and integer on every row."
                )
            quantities.append(int(raw))
        del remaining[: len(group)]
    positive = sum(x for x in quantities if x > 0)
    negative = sum(x for x in quantities if x < 0)
    return _total_answer(
        labels[identifier], key, labels[measure], positive, negative, len(rows)
    )


def _total_answer(identifier, key, measure, positive, negative, count):
    """Lead with the verified total. Only explain offsets when both signs occur."""
    label = {
        "invoiceno": "Invoice",
        "orderno": "Order",
        "stockcode": "Stock code",
    }.get(identifier.casefold(), identifier)
    net = positive + negative
    if measure.casefold() in {"quantity", "units"}:
        unit = "unit" if abs(net) == 1 else "units"
        total = f"{net:,} {unit}"
    else:
        total = f"{measure} totals {net:,}"
    rows = "row" if count == 1 else "rows"
    answer = f"{total} across {count:,} {rows} for {label} {key}."
    if positive and negative:
        answer += f" Positive entries total {positive:,} and negative entries total {negative:,}."
    return answer
