# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""MSAA listing corroboration is scoped to one specific Google Flights trip."""

from datetime import date
from unittest.mock import Mock

import pytest

from gaia.computer.errors import Refused
from gaia.computer.providers.windows import flight_accessibility as access
from gaia.computer.providers.windows.managed_site import flight_request
from gaia.computer.providers.windows.weekends import WeekendSearch

FLIGHT = flight_request("SEA to LAS 2027-02-05 2027-02-08")
ROWS = [
    (46, 0, "Change ticket type. Round trip", None),
    (46, 0, "Where from? Seattle SEA", None),
    (46, 0, "Where to? Las Vegas LAS", None),
    (42, 0, "Departure", "Fri, Feb 5"),
    (42, 0, "Return", "Mon, Feb 8"),
    (
        44,
        0,
        "Track prices from Seattle to Las Vegas departing 2027-02-05 and returning 2027-02-08",
        None,
    ),
    (43, 0, "Date grid", None),
    (30, 0, "From 153 US dollars round trip total. One stop.", None),
]


@pytest.mark.parametrize("flag", [0x8000, 0x10000, 0x20000000])
def test_hidden_or_protected_fare_never_wins(flag):
    rows = ROWS + [(30, flag, "From 9 US dollars round trip total.", None)]
    assert access._listing(rows, FLIGHT)["lowest_listed_round_trip_usd"] == 153


@pytest.mark.parametrize(
    "rows",
    [
        ROWS[:-1],
        ROWS[1:],
        ROWS + [(18, 0, "Dialog", None)],
        ROWS + [(43, 0, "Cancel", None)],
        ROWS + [(46, 0, "Where to? Phoenix PHX", None)],
        ROWS + [(42, 0, "Departure", "Thu, Feb 4")],
        ROWS[:6] + ROWS[7:],
        ROWS[:5] + ROWS[6:],
    ],
)
def test_incomplete_or_contradictory_listing_refused(rows):
    with pytest.raises(Refused):
        access._listing(rows, FLIGHT)


def test_recovery_binds_cards_to_one_visible_dated_document():
    name = (
        "From 153 US dollars round trip total. Nonstop flight with West. "
        "Leaves Seattle at 9:31 PM on Friday, February 5 and arrives at "
        "Las Vegas at 12:21 AM on Saturday, February 6. Total duration 2 hr 50 min."
    )
    rows = ROWS[:-1] + [
        (30, 0, name, None),
        (30, 0x8000, name.replace("153", "9"), None),
    ]
    search, cards = access._listing(rows, FLIGHT, include_cards=True)
    assert search == access._listing(rows, FLIGHT)
    assert cards == [
        dict(
            airline="West",
            depart="9:31 PM",
            arrive="12:21 AM (+1d)",
            stops="Nonstop",
            round_trip_usd=153,
        )
    ]
    rows.append((30, 0, name.replace("Friday", "Sunday"), None))
    assert access._listing(rows, FLIGHT, include_cards=True)[1] == []
    with pytest.raises(Refused):
        access._listing(rows + [(18, 0, "Dialog", None)], FLIGHT, include_cards=True)


def test_reader_rechecks_ownership_before_returning(monkeypatch):
    controls = Mock()
    controls._com.side_effect = lambda read, timeout: read(Mock())
    site = Mock(url=FLIGHT.url)
    site.owns.side_effect = [True, False]
    monkeypatch.setattr(access, "_nodes", lambda *args: ROWS)
    with pytest.raises(Refused, match="window changed"):
        access.read_listing(controls, site, FLIGHT, Mock())


def test_listing_recovery_cannot_inject_click():
    request = {"_month": 2, "_index": 0, "_turn": 1, "value": "SEA to LAS"}
    task = WeekendSearch(request)
    task.groups = [[date(2027, 2, 5)]]
    session = Mock()
    session.dispatch.side_effect = [
        {"confirmed": True},
        {
            "source": "MSAA listing",
            "flight_search": access._listing(ROWS, FLIGHT),
            "results": [],
        },
    ]
    result = task.step(session, request, None)
    assert result["msaa_listings"] == 1 and not result["more"]
    assert "USD 153 (listing)" in result["summary"]
    assert [call.args[0]["operation"] for call in session.dispatch.call_args_list] == [
        "open",
        "controls",
    ]


def test_wait_for_real_document_before_attaching(monkeypatch):
    controls = Mock()
    controls.win.text.side_effect = [
        "",
        "about:blank",
        "Seattle to Las Vegas | Google Flights",
    ]
    site = Mock()
    monkeypatch.setattr(access.time, "sleep", Mock())
    access.wait_for_document(controls, site, access.time.monotonic() + 2)
    assert site.owns.call_count == 3
    assert controls.input_guard.watch.return_value.call_count == 3
    controls.win.text.side_effect = ["about:blank"]
    with pytest.raises(Refused, match="finish opening"):
        access.wait_for_document(controls, site, 0)
    site.owns.return_value = False
    with pytest.raises(Refused, match="window changed"):
        access.wait_for_document(controls, site, 0)


def test_pending_document_is_distinct_from_wrong_trip():
    with pytest.raises(access.ListingPending):
        access._listing(ROWS[:-1], FLIGHT)
    with pytest.raises(Refused, match="dated Google Flights listing"):
        access._listing(ROWS, flight_request("SEA to LAS 2027-02-12 2027-02-15"))
