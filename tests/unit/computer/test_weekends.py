# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Weekend comparison boundaries and verified grid evidence."""

from datetime import date, timedelta
from unittest.mock import Mock

import pytest

from gaia.computer.errors import Refused
from gaia.computer.providers.windows.weekends import (
    WeekendSearch,
    fares,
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
                assert sum(groups, []) == [
                    day
                    for i in range(31)
                    if (day := today + timedelta(days=i)).month == month
                    and day.weekday() in (3, 4)
                ]
    assert weekends(date(2026, 12, 18), 2)[0] == [date(2027, 2, 4), date(2027, 2, 5)]
    assert pair(date(2026, 12, 31)) == "Dec 31 to Jan 3"


def test_fares_require_exact_stay_currency_weekday_and_anchor():
    days = weekends(date(2027, 2, 1), 2)[0]
    grid = dict(
        selected="Feb 5 to Feb 8",
        lowest_first=[
            "$19, Feb 4 to Feb 8",
            "$21, Feb 3 to Feb 6",
            "$148, Feb 4 to Feb 7",
            "$208, Feb 5 to Feb 8",
        ],
    )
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
    request = dict(_turn=1, _index=0, _month=2, value="SEA to LAS")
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
            "selected": "Feb 5 to Feb 8",
            "lowest_first": ["$144, Feb 5 to Feb 8"],
        }
    }
    session.dispatch.side_effect = [listing, page, page]
    result = task.step(session, request, None)
    assert session.controls.invoke_date_grid is False
    assert result["more"]
    assert "1 of 8" in result["summary"] and "Incomplete" in result["summary"]
    assert [call.args[0]["operation"] for call in session.dispatch.call_args_list] == [
        "open",
        "click",
        "controls",
    ]
    with pytest.raises(Refused):
        task.step(session, request, None)
    session.dispatch.side_effect = [listing]
    with pytest.raises(Refused, match="route"):
        task.step(session, dict(request, _index=1), None)
    assert session.dispatch.call_count == 4


def test_masked_grid_uses_only_verified_listings():
    request = dict(_turn=1, _index=0, _month=2, value="SEA to LAS")
    task = WeekendSearch(request)
    task.groups = weekends(date(2027, 2, 1), 2)
    session = Mock()

    def opened(day, price):
        return dict(
            confirmed=True,
            flight_search={
                "trip": "Round trip",
                "from": "Seattle SEA",
                "to": "Las Vegas LAS",
                "dates_iso": [str(day), str(day + timedelta(days=3))],
                "results_status": "loaded",
                "lowest_listed_round_trip_usd": price,
            },
            results=[dict(address="Date grid [abcdef123456]", actions=["click"])],
        )

    thu, fri = task.groups[0]
    session.dispatch.side_effect = [
        opened(fri, 208),
        dict(confirmed=True, calendar_status="loading"),
        dict(status="loading"),
        opened(thu, 148),
    ]
    result = task.step(session, request, None)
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
