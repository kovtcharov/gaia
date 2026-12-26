# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Read one managed flight listing through MSAA if Chrome exposes no UIA tree."""

import time
from types import SimpleNamespace

from gaia.computer.errors import Refused
from gaia.computer.providers.windows.managed_site import (
    date_picker,
    flight_search,
    listing_sample,
)

# oleacc.h: ROLE_SYSTEM_*, STATE_SYSTEM_{INVISIBLE,OFFSCREEN,PROTECTED}.
_ROLES = {
    30: "link",
    37: "tab",
    42: "field",
    43: "button",
    44: "checkbox",
    46: "combo box",
}
_HIDDEN = 0x8000 | 0x10000 | 0x20000000


class ListingPending(Refused):
    """A fresh document is not populated yet. No input was sent."""


def wait_for_document(controls, site, deadline):
    """Avoid binding to Chrome's transient blank renderer during navigation."""
    check = controls.input_guard.watch()
    while True:
        check()
        if not site.owns(site.hwnd, controls.win.pid(site.hwnd)):
            raise Refused("The dedicated Google Flights window changed.")
        # Readiness only. The full trip is still verified independently.
        if "Google Flights" in controls.win.text(site.hwnd):
            return
        if time.monotonic() >= deadline:
            raise Refused("The Google Flights page did not finish opening.")
        time.sleep(0.1)


def _listing(nodes, flight, *, include_cards=False):
    rows = []
    for role, flags, name, value in nodes:
        if flags & _HIDDEN:
            continue
        if role == 18 or name in {"Cancel", "Close dialog"}:
            raise Refused("A dialog covers the Google Flights listing.")
        if role in _ROLES:
            item = SimpleNamespace(name=name, role=_ROLES[role], is_password=False)
            rows.append((item, {"value": value}))
    search = flight_search(rows)
    if not search or (flight.matches(search) and not search.get("results_status")):
        raise ListingPending("The Google Flights listing is still loading.")
    if (
        not flight.matches(search)
        or search.get("results_status") != "loaded"
        or date_picker(rows)
        or not any(i.role == "button" and i.name == "Date grid" for i, _ in rows)
    ):
        raise Refused("Windows could not verify a dated Google Flights listing.")
    if include_cards:
        links = ({"name": i.name} for i, _ in rows if i.role == "link")
        return search, listing_sample(links, search)
    return search


def _nodes(ui, hwnd, check):
    import ctypes
    from ctypes import wintypes

    import comtypes.client
    from comtypes.automation import VARIANT

    acc = comtypes.client.GetModule("oleacc.dll")
    ole = ctypes.WinDLL("oleacc")
    doc = ctypes.POINTER(acc.IAccessible)()
    if (
        ole.AccessibleObjectFromWindow(
            wintypes.HWND(hwnd),
            wintypes.DWORD(-4),
            ctypes.byref(acc.IAccessible._iid_),
            ctypes.byref(doc),
        )
        or not doc
    ):
        raise ListingPending("Chrome has not exposed its document yet.")
    found = False
    stack = [(doc, False)]
    remaining = 2048
    while stack:
        ui.cancel.check()
        if remaining % 32 == 0:
            check()
        node, inside = stack.pop()
        remaining -= 1
        role, flags = node.accRole[0], node.accState[0]
        if flags & _HIDDEN:
            continue
        if role == 15:
            if found:
                raise Refused("Chrome exposed more than one document.")
            if "Google Flights" not in (node.accName[0] or ""):
                raise ListingPending("The Google Flights document is still loading.")
            inside = found = True
        if (inside and role in _ROLES) or role == 18:
            name = node.accName[0] or ""
            value = (
                node.accValue[0]
                if role == 42 and name in ("Departure", "Return")
                else None
            )
            yield role, flags, name, value
            if role == 30:
                continue  # A fare link already contains the total.
        count = node.accChildCount
        if count == 0:
            continue
        if count < 0 or count + len(stack) > remaining:
            raise Refused("Google Flights exceeded the accessibility read limit.")
        children = (VARIANT * count)()
        actual = ctypes.c_long()
        if (
            ole.AccessibleChildren(node, 0, count, children, ctypes.byref(actual))
            or actual.value != count
        ):
            raise ListingPending(
                "Google Flights changed during the accessibility read."
            )
        for i in reversed(range(count)):
            if children[i].vt != 9:  # VT_DISPATCH
                raise Refused(
                    "Google Flights exposed an unsupported accessibility node."
                )
            stack.append((children[i].value.QueryInterface(acc.IAccessible), inside))


def read_listing(controls, site, flight, check, *, include_cards=False):
    """No actions, coordinates or references escape this observation."""

    def verify():
        check()
        if site.url != flight.url or not site.owns(
            site.hwnd, controls.win.pid(site.hwnd)
        ):
            raise Refused("The dedicated Google Flights window changed.")

    verify()
    search = controls._com(
        lambda ui: _listing(
            _nodes(ui, site.hwnd, verify), flight, include_cards=include_cards
        ),
        timeout=4,
    )
    verify()
    return search
