# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Weekend comparison boundaries and verified grid evidence."""

from datetime import date, timedelta
from unittest.mock import Mock

import pytest

from gaia.computer.errors import Refused
from gaia.computer.providers.windows.flight_accessibility import ListingPending
from gaia.computer.providers.windows.weekends import (
    FlexibleMonthSearch,
    WeekendSearch,
    fares,
    month_grids,
    month_prices,
    pair,
    weekends,
)


def test_weekend_groups_across_calendar():
    for year in range(2024, 2050):
        for month in range(1, 13):
            first = date(year, month, 1)
            for today in [
                first,
                first + timedelta(days=13),
                first + timedelta(days=27),
            ]:
                groups = weekends(today, month)
                assert len(groups) <= 5
                assert all(len(group) <= 2 for group in groups)
                assert [day for group in groups for day in group] == [
                    day
                    for i in range(31)
                    if (day := today + timedelta(days=i)).month == month
                    and day.weekday() in (3, 4)
                ]
    assert weekends(date(2026, 12, 18), 2)[0] == [date(2027, 2, 4), date(2027, 2, 5)]
    assert pair(date(2026, 12, 31)) == "Dec 31 to Jan 3"


def test_fares_require_exact_stay_currency_weekday_and_anchor():
    days = weekends(date(2027, 2, 1), 2)[0]
    grid = {
        "year": 2027,
        "selected": "Feb 5 to Feb 8",
        "lowest_first": [
            "$19, Feb 4 to Feb 8",
            "$21, Feb 3 to Feb 6",
            "$148, Feb 4 to Feb 7",
            "$208, Feb 5 to Feb 8",
        ],
    }
    assert fares(grid, days) == dict(zip(days, [148, 208]))
    assert not fares(dict(grid, year=2026), days)
    assert not fares(dict(grid, selected="Feb 4 to Feb 7"), days)
    grid["weekday_headers"] = {"Feb 4": "Wed"}
    assert fares(grid, days) == {days[1]: 208}
    grid["lowest_first"].append("$30, Feb 5 to Feb 8")
    assert not fares(grid, days)
    grid["lowest_first"] = ["€19, Feb 4 to Feb 7", "£35, Feb 5 to Feb 8"]
    assert not fares(grid, days)


def test_verified_grid_only_rereads_missing_prices(monkeypatch):
    class Today(date):
        @classmethod
        def today(cls):
            return date(2027, 2, 1)

    monkeypatch.setattr("gaia.computer.providers.windows.weekends.date", Today)
    request = {"_turn": 1, "_index": 0, "_month": 2, "value": "SEA to LAS"}
    task = WeekendSearch(request)
    session = Mock()
    listing = {
        "confirmed": True,
        "flight_search": {
            "from": "Seattle SEA",
            "to": "Vegas LAS",
            "trip": "Round trip",
            "dates_iso": ["2027-02-05", "2027-02-08"],
        },
        "results": [{"address": "Date grid [abcdef123456]", "actions": ["click"]}],
    }
    page = {
        "calendar": {
            "year": 2027,
            "selected": "Feb 5 to Feb 8",
            "lowest_first": ["$144, Feb 5 to Feb 8"],
        }
    }
    session.dispatch.side_effect = [listing, page, page, listing]
    result = task.step(session, request, None)
    assert session.controls.invoke_date_grid is False
    assert not result["more"]
    assert "1 of 8" in result["summary"] and "Feb 4 to Feb 7" in result["summary"]
    assert result["status"] == "error" and not result["confirmed"]
    assert [call.args[0]["operation"] for call in session.dispatch.call_args_list] == [
        "open",
        "click",
        "controls",
        "open",
    ]
    with pytest.raises(Refused):
        task.step(session, request, None)
    assert "route" in result["observation_error"]
    assert "stopped" in result["summary"]


@pytest.mark.parametrize("stale", ["loading", "moved", "unconfirmed", "changed_trip"])
def test_masked_grid_uses_only_verified_listings(stale):
    request = {"_turn": 1, "_index": 0, "_month": 2, "value": "SEA to LAS"}
    task = WeekendSearch(request)
    task.groups = weekends(date(2027, 2, 1), 2)
    session = Mock()

    def opened(day, price):
        return {
            "confirmed": True,
            "flight_search": {
                "trip": "Round trip",
                "from": "Seattle SEA",
                "to": "Las Vegas LAS",
                "dates_iso": [str(day), str(day + timedelta(days=3))],
                "results_status": "loaded",
                "lowest_listed_round_trip_usd": price,
            },
            "results": [{"address": "Date grid [abcdef123456]", "actions": ["click"]}],
        }

    thu, fri = task.groups[0]
    session.dispatch.side_effect = [
        opened(fri, 208),
        {"confirmed": True, "calendar_status": "loading"},
        {"status": "loading"},
        opened(thu, 148),
    ]
    if stale != "loading":
        session.dispatch.side_effect = [
            opened(fri, 208),
            (
                Refused("The date grid button moved. No click sent.")
                if stale == "moved"
                else {"error": "Could not confirm", "unconfirmed_change": True}
            ),
            opened(thu if stale == "changed_trip" else fri, 208),
            opened(thu, 148),
        ]
    result = task.step(session, request, None)
    if stale == "changed_trip":
        assert "1 of 8" in result["summary"] and not result["confirmed"]
        assert session.dispatch.call_count == 3
        return
    assert "2 of 8" in result["summary"]
    assert result["summary"].index("148 (listing)") < result["summary"].index(
        "208 (listing)"
    )
    assert [call.args[0]["operation"] for call in session.dispatch.call_args_list] == [
        "open",
        "click",
        "controls",
        "open",
    ]


def test_retire_only_matching_comparison_page(monkeypatch):
    from gaia.computer.providers.windows import managed_site, windows

    flight = managed_site.flight_request("SEA to LAS 2027-02-05 2027-02-08")
    old = managed_site.ManagedSite(flight.url)
    new = managed_site.ManagedSite(flight.url)
    for site, hwnd in [(old, 11), (new, 22)]:
        site.hwnd = hwnd
        site.process = Mock(pid=100 + hwnd)
        site.process.poll.return_value = None
    controls = Mock(managed_site=new)
    controls.win.pid.side_effect = lambda hwnd: 100 + hwnd
    controls.win.foreground.return_value = new.hwnd
    ui = Mock()
    controls._com.side_effect = lambda read, timeout: read(ui)
    search = {
        "trip": "Round trip",
        "from": "Seattle SEA",
        "to": "Vegas LAS",
        "dates_iso": list(flight.dates),
    }
    monkeypatch.setattr(managed_site, "flight_search", lambda rows: search)
    monkeypatch.setattr(managed_site, "date_picker", lambda rows: None)
    api = Mock()
    monkeypatch.setattr(windows, "_api", lambda: api)

    def show(*labels):
        ui.walk.return_value = [(Mock(), {}, None) for _ in labels]
        for row, label in zip(ui.walk.return_value, labels):
            row[0].name = label

    show("Date grid")
    assert not old.retire_comparison(controls, flight, True, Mock())
    show("$139, Feb 4 to Feb 7, selected", "Cancel")
    assert not old.retire_comparison(controls, flight, True, Mock())
    show("Dates", "Departure", "Return", "Cancel", *(["0000"] * 7))
    search["to"] = "Other LAX"
    assert not old.retire_comparison(controls, flight, True, Mock())
    api.PostMessageW.assert_not_called()
    search["to"] = "Vegas LAS"
    assert old.retire_comparison(controls, flight, True, Mock())
    api.PostMessageW.assert_called_once_with(old.hwnd, windows.WM_CLOSE, 0, 0)


def test_february_crossing_requires_both_weekdays():
    days = weekends(date(2027, 2, 1), 2)[-1]
    grid = {
        "year": "Not verified. Omit year.",
        "selected": "Feb 26 to Mar 1",
        "weekday_headers": {
            "Feb 25": "Thu",
            "Feb 26": "Fri",
            "Feb 28": "Sun",
            "Mar 1": "Mon",
        },
        "lowest_first": [
            "$92, Feb 25 to Feb 26",
            "$112, Feb 25 to Feb 28",
            "$112, Feb 26 to Mar 1",
        ],
    }
    assert fares(grid, days) == dict(zip(days, [112, 112]))
    del grid["weekday_headers"]["Mar 1"]
    assert fares(grid, days) == {days[0]: 112}
    grid["weekday_headers"]["Feb 28"] = "Sat"
    assert not fares(grid, days)


def test_empty_document_releases_only_its_own_client():
    from gaia.computer.providers.windows.controls import ControlProvider

    client = object()
    provider = Mock(_uia=client)
    ControlProvider._release_empty_document(provider, object())
    assert provider._uia is client
    ControlProvider._release_empty_document(provider, client)
    assert provider._uia is None


@pytest.mark.parametrize("changed", [False, True])
def test_loading_retry_is_read_only_and_once_per_search(changed):
    task = WeekendSearch({"_turn": 1, "_month": 2, "value": "SEA to LAS"})
    session = Mock()
    site = session.site
    site.hwnd = 42
    pending = ListingPending("loading")

    def observe(request, approval, **kwargs):
        if request["operation"] == "open":
            return {"confirmed": True}
        assert request["operation"] == "controls" and kwargs["fresh_window"]
        if changed:
            site.hwnd += 1
        raise pending

    session.dispatch.side_effect = observe
    for count in (2 if changed else 3, 2):
        session.dispatch.reset_mock()
        with pytest.raises(ListingPending):
            task._open(session, None, date(2027, 2, 5), grid_open=True)
        assert session.dispatch.call_count == count
        assert [c.args[0]["operation"] for c in session.dispatch.call_args_list] == [
            "open",
            *(["controls"] * (count - 1)),
        ]


def test_month_rechecks_loading_without_a_second_click(monkeypatch):
    class Today(date):
        @classmethod
        def today(cls):
            return date(2027, 2, 1)

    monkeypatch.setattr("gaia.computer.providers.windows.weekends.date", Today)
    request = {"_turn": 1, "_index": 0, "_month": 2, "value": "SEA to LAS"}
    task = FlexibleMonthSearch(request)
    session = Mock()
    listing = {
        "confirmed": True,
        "flight_search": {
            "from": "Seattle SEA",
            "to": "Vegas LAS",
            "trip": "Round trip",
            "dates_iso": ["2027-02-04", "2027-02-07"],
        },
        "results": [{"address": "Date grid [abcdef123456]", "actions": ["click"]}],
    }
    page = {
        "calendar": {
            "year": 2027,
            "selected": "Feb 4 to Feb 7",
            "lowest_first": ["$144, Feb 4 to Feb 7", "$90, Feb 1 to Feb 6"],
        }
    }
    session.dispatch.side_effect = [listing, {"status": "loading"}, page]
    result = task.step(session, request, None)
    assert result["more"]
    assert "2 distinct date pairs across 1 of 4" in result["summary"]
    assert result["summary"].index("USD 90") < result["summary"].index("USD 144")
    assert [call.args[0]["operation"] for call in session.dispatch.call_args_list] == [
        "open",
        "click",
        "controls",
    ]
    with pytest.raises(Refused):
        task.step(session, request, None)
    stopped = task._summary(task.groups[0][0], stopped="changed")
    assert not stopped["confirmed"] and not stopped["more"]
    assert "USD 90" in stopped["summary"]


def test_month_dates_and_evidence():
    for year in range(2024, 2050):
        for month in range(1, 13):
            today = date(year, month, 1)
            groups = month_grids(today, month)
            assert 4 <= len(groups) <= 5
            for (day,) in groups:
                assert today <= day and (day + timedelta(days=3)).month == month
    today = date(2026, 12, 20)
    days = month_grids(today, 2)[0]
    grid = dict(
        year=2027,
        selected="Feb 4 to Feb 7",
        lowest_first=[
            "$91, Feb 1 to Feb 4",
            "$1, Jan 31 to Feb 4",
            "$2, Feb 4 to Feb 11",
            "$6, Feb 5 to Feb 4",
            "$7, Feb 5 to Feb 5",
            "$7, Feb 4 to Feb 6",
            "$8, Feb 4 to Feb 6",
            "€1, Feb 1 to Feb 5",
            "$9, Feb 1 to Feb 3",
        ],
    )
    expected = {(date(2027, 2, 1), date(2027, 2, 4)): 91}
    assert month_prices(grid, days, today) == expected
    assert not month_prices(dict(grid, year=2028), days, today)
    assert not month_prices(dict(grid, selected="Feb 1 to Feb 4"), days, today)
    assert not month_prices(grid, days, date(2027, 2, 2))
    grid.pop("year")
    assert not month_prices(grid, days, today)
    grid["weekday_headers"] = {"Feb 1": "Mon", "Feb 4": "Thu"}
    assert month_prices(grid, days, today) == expected


def test_masked_month_retains_only_verified_listings(monkeypatch):
    class Today(date):
        @classmethod
        def today(cls):
            return date(2027, 2, 1)

    monkeypatch.setattr("gaia.computer.providers.windows.weekends.date", Today)
    request = {"_turn": 1, "_index": 0, "_month": 2, "value": "SEA to LAS"}
    task = FlexibleMonthSearch(request)
    session = Mock()
    listing = {
        "confirmed": True,
        "flight_search": {
            "from": "Seattle SEA",
            "to": "Vegas LAS",
            "trip": "Round trip",
            "results_status": "loaded",
            "lowest_listed_round_trip_usd": 199,
            "dates_iso": ["2027-02-04", "2027-02-07"],
        },
        "results": [{"address": "Date grid [abcdef123456]", "actions": ["click"]}],
    }
    task.groups = task.groups[:1]
    session.dispatch.side_effect = [
        listing,
        {"calendar_status": "loading"},
        {"status": "loading"},
    ]
    result = task.step(session, request, None)
    assert not result["more"] and not result["confirmed"]
    assert "individual three-night" in result["summary"]
    assert "Feb 4 to Feb 7 — USD 199" in result["summary"]
    assert "distinct date pairs" not in result["summary"]

    task = FlexibleMonthSearch(request)
    task.groups = task.groups[:1]
    page = {
        "calendar": {
            "year": 2027,
            "selected": "Feb 4 to Feb 7",
            "lowest_first": ["$200, Feb 4 to Feb 7"],
        }
    }
    session.dispatch.side_effect = [listing, page]
    result = task.step(session, request, None)
    assert result["confirmed"] and not result["more"]
    assert "USD 200" in result["summary"] and "199" not in result["summary"]
    assert "listing" not in result["summary"]
