# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Compare flexible round trips and three-night weekends via live date grids."""

import re
from calendar import monthrange
from datetime import date, timedelta

from gaia.computer.errors import NotFound, Refused, UserInterrupted
from gaia.computer.providers.windows.flight_accessibility import ListingPending
from gaia.computer.providers.windows.managed_site import (
    _MONTHS,
    _WEEKDAYS,
    _short_date,
    flight_request,
)


def weekends(today, month):
    """Group Thursday and Friday departures sharing a single date grid."""
    start = date(today.year + (month < today.month), month, 1)
    groups = {}
    day = max(today, start)
    while day.month == month:
        if day.weekday() in (3, 4):
            friday = day + timedelta(days=4 - day.weekday())
            groups.setdefault(friday, []).append(day)
        day += timedelta(days=1)
    return list(groups.values())


def pair(day):
    return f"{_short_date(day)} to {_short_date(day + timedelta(days=3))}"


def fares(grid, days):
    anchor = days[-1]
    # The listing already proved both ISO dates. Chrome omits the grid
    # year across month boundaries. Require weekday evidence in that case.
    year = grid.get("year")
    if grid.get("selected") != pair(anchor) or (
        isinstance(year, int) and year != anchor.year
    ):
        return {}
    headers = grid.get("weekday_headers", {})
    prices = {}
    for day in days:
        if any(
            headers.get(
                _short_date(d), _WEEKDAYS[d.weekday()] if year == anchor.year else None
            )
            != _WEEKDAYS[d.weekday()]
            for d in (day, day + timedelta(days=3))
        ):
            continue
        values = [
            int(match[1])
            for label in grid.get("lowest_first", [])
            if (
                match := re.fullmatch(
                    r"[$]([1-9][0-9]{0,5}), " + re.escape(pair(day)), label
                )
            )
        ]
        if len(values) == 1:
            prices[day] = values[0]
    return prices


def month_grids(today, month):
    """Center each seven-column departure grid on a dated round trip."""
    year = today.year + (month < today.month)
    first = max(today, date(year, month, 1))
    last = date(year, month, monthrange(year, month)[1])
    if first >= last:
        return []
    return [
        [min(first + timedelta(days=i + 3), last - timedelta(days=3))]
        for i in range(0, (last - first).days, 7)
        if first <= last - timedelta(days=3)
    ]


def month_prices(grid, days, today):
    anchor = days[-1]
    year = grid.get("year")
    if grid.get("selected") != pair(anchor) or (
        isinstance(year, int) and year != anchor.year
    ):
        return {}
    headers = grid.get("weekday_headers", {})
    dates = {}
    for offset in range(-3, 7):
        day = anchor + timedelta(days=offset)
        if day < today or day.month != anchor.month:
            continue
        label = _short_date(day)
        weekday = _WEEKDAYS[day.weekday()]
        if headers.get(label, weekday if year == anchor.year else None) == weekday:
            dates[label] = day
    prices = {}
    seen = set()
    for label in grid.get("lowest_first", []):
        match = re.fullmatch(r"[$]([1-9][0-9]{0,5}), (.+) to (.+)", label)
        if not match:
            continue
        start, end = dates.get(match[2]), dates.get(match[3])
        if (
            not start
            or not end
            or start >= end
            or end < anchor
            or (start - anchor).days > 3
        ):
            continue
        key = (start, end)
        if key in seen:
            prices.pop(key, None)
        else:
            seen.add(key)
            prices[key] = int(match[1])
    return prices


class WeekendSearch:
    groups_for = staticmethod(weekends)
    grid_prices = staticmethod(fares)

    def __init__(self, request):
        route = flight_request(request["value"])
        self.route = " to ".join(route.codes)
        self.turn = request["_turn"]
        self.today = date.today()
        self.groups = self.groups_for(self.today, request["_month"])
        self.index = 0
        self.prices = {}
        self.previous = None
        self.listed = set()
        self.accessibility_reads = 0
        self.rechecked_loading = False

    def step(self, session, request, approval):
        if (
            request["_turn"] != self.turn
            or request["_index"] != self.index
            or self.index >= len(self.groups)
        ):
            raise Refused("No remaining dates for this comparison.")
        days = self.groups[self.index]
        self.index += 1
        try:
            self._compare(session, approval, days)
        except UserInterrupted:
            raise
        except (Refused, NotFound) as exc:
            if not self.prices:
                raise
            return self._summary(days[-1], stopped=str(exc))
        return self._summary(days[-1])

    def _compare(self, session, approval, days):
        anchor = days[-1]
        buttons, listing = self._open(session, approval, anchor, grid_open=True)
        # Filter exact date pairs in fares(). The generic stay filter cannot
        # disambiguate leap years and would discard the selected February cell.
        common = {"app": "app:managedchrome"}
        self._record_listing(anchor, listing)
        if not buttons:
            self._other_listing(session, approval, days)
            return
        session.controls.invoke_date_grid = True
        try:
            page = session.dispatch(
                dict(common, operation="click", control=buttons[0]), approval
            )
        except UserInterrupted:
            raise
        except (NotFound, Refused) as exc:
            if (
                not isinstance(exc, NotFound)
                and str(exc) != "The date grid button moved. No click sent."
            ):
                raise
            page = {"unconfirmed_change": True}
        finally:
            session.controls.invoke_date_grid = False
        if page.get("unconfirmed_change"):
            # Never replay a stale reference. Continue only when a fresh read
            # proves we are still on the exact listing with no dialog open.
            old, flight, _ = self.previous
            observed = session.dispatch(
                dict(common, operation="controls", query="Date grid"), approval
            )
            current = observed.get("flight_search")
            if (
                session.site is not old
                or not flight.matches(current)
                or current.get("results_status") != "loaded"
                or observed.get("calendar")
                or observed.get("dialog")
                or not any(
                    r["address"].startswith("Date grid [")
                    for r in observed.get("results", [])
                )
            ):
                raise Refused(
                    "Could not verify the original listing after opening the date grid."
                )
            self.previous = old, flight, False
            self._record_listing(anchor, current)
            self._other_listing(session, approval, days)
            return
        if page.get("error"):
            raise Refused(
                "Could not confirm the date grid. I stopped before another click."
            )
        grid = page.get("calendar") or {}
        prices = self.grid_prices(grid, days)
        if len(prices) < len(days):
            page = session.dispatch(
                dict(common, operation="controls", query="Scroll"), approval
            )
            grid = page.get("calendar") or {}
            prices = self.grid_prices(grid, days)
        loading = not grid and page.get("status") == "loading"
        if not loading and grid.get("selected") != pair(anchor):
            raise Refused("Could not verify the selected dates in Google Flights.")
        self.prices.update(prices)
        self.listed.difference_update(prices)
        if len(days) == 2 and days[0] not in prices:
            self._other_listing(session, approval, days)

    def _other_listing(self, session, approval, days):
        if len(days) == 2:
            _, other = self._open(session, approval, days[0], grid_open=False)
            self._record_listing(days[0], other)

    def _summary(self, anchor, stopped=""):
        total = sum(map(len, self.groups))
        rows = sorted(self.prices.items(), key=lambda item: (item[1], item[0]))
        name = f"{_MONTHS[anchor.month-1]} {anchor.year}"
        answer = (
            f"Google Flights · {self.route} round trip · {name} departures\n\n"
            f"Verified {len(rows)} of {total} three-night trips (Thu–Sun or Fri–Mon)."
        )
        if rows:
            answer += "\n\n" + "\n".join(
                f"- {pair(day)} — USD {price}"
                + (" (listing)" if day in self.listed else "")
                for day, price in rows
            )
        if self.listed:
            answer += "\n\nListing prices are the lowest I saw when the grid was unavailable. Fares may change."
        if len(rows) < total:
            missing = [
                pair(day)
                for group in self.groups
                for day in group
                if day not in self.prices
            ]
            answer += (
                "\n\nI couldn't verify "
                + ", ".join(missing)
                + ". Other dates may be cheaper."
            )
        if stopped:
            answer += " I stopped when the page could no longer be verified."
        result = {
            "confirmed": True,
            "more": not stopped and self.index < len(self.groups),
            "summary": answer,
        }
        if self.accessibility_reads:
            result["msaa_listings"] = self.accessibility_reads
        if not result["more"] and len(rows) < total:
            result.update(
                status="error", error="Weekend comparison incomplete.", confirmed=False
            )
        if stopped:
            result["observation_error"] = stopped
        return result

    def _store_listing(self, day, price):
        self.listed.add(day)
        self.prices[day] = price

    def _record_listing(self, day, search):
        price = search.get("lowest_listed_round_trip_usd")
        if (
            search.get("results_status") == "loaded"
            and type(price) is int
            and price > 0
        ):
            self._store_listing(day, price)

    def _open(self, session, approval, anchor, *, grid_open):
        trip = f"{self.route} {anchor} {anchor + timedelta(days=3)}"
        flight = flight_request(trip)
        opened = session.dispatch(
            {
                "operation": "open",
                "query": "Google Flights",
                "value": trip,
                "_new_dated_grid": True,
            },
            approval,
        )
        if opened.get("reused") or not opened.get("confirmed"):
            raise Refused("Could not verify a fresh Google Flights window.")
        if not opened.get("results"):
            # Chrome may expose a blank renderer beyond the initial read
            # budget. Allow one extra observation per comparison, never
            # replaying an open or click, or following a changed window.
            site = session.site
            hwnd = site.hwnd
            query = {
                "operation": "controls",
                "app": "app:managedchrome",
                "query": "Date grid",
                "_weekend": True,
            }
            try:
                opened = session.dispatch(query, approval, fresh_window=True)
            except ListingPending:
                if (
                    self.rechecked_loading
                    or session.site is not site
                    or site.hwnd != hwnd
                ):
                    raise
                self.rechecked_loading = True
                opened = session.dispatch(query, approval, fresh_window=True)
        buttons = [
            row["address"]
            for row in opened.get("results", [])
            if re.fullmatch(r"Date grid \[[a-f0-9]{12}\]", row["address"])
            and "click" in row["actions"]
        ]
        listing_only = opened.get("source") == "MSAA listing" and not buttons
        if not flight.matches(opened.get("flight_search")) or (
            not listing_only and len(buttons) != 1
        ):
            raise Refused("Could not verify the route, dates and date grid.")
        if self.previous:
            old, prior, had_grid = self.previous
            if not old.retire_comparison(
                session.controls, prior, had_grid, session.controls.input_guard.watch()
            ):
                raise Refused("The previous Google Flights window changed.")
        if listing_only:
            self.accessibility_reads += 1
        self.previous = session.site, flight, grid_open and not listing_only
        return buttons, opened["flight_search"]


class FlexibleMonthSearch(WeekendSearch):
    groups_for = staticmethod(month_grids)

    def __init__(self, request):
        super().__init__(request)
        self.verified = set()

    def _store_listing(self, day, price):
        # The containing listing was verified against both ISO dates in _open.
        # Keep the anchor quote only until we have that exact cell from a grid.
        key = (day, day + timedelta(days=3))
        if key not in self.prices:
            self.listed.add(key)
            self.prices[key] = price

    def grid_prices(self, grid, days):
        prices = month_prices(grid, days, self.today)
        if prices:
            self.verified.add(days[-1])
        return prices

    def _summary(self, anchor, stopped=""):
        total = len(self.groups)
        rows = sorted(self.prices.items(), key=lambda item: (item[1], item[0]))
        more = not stopped and self.index < total
        answer = f"Google Flights · {self.route} round trip · {_MONTHS[anchor.month-1]} {anchor.year}\n\n"
        if self.verified:
            answer += (
                f"Verified {len(rows) - len(self.listed)} distinct date pairs "
                f"across {len(self.verified)} of {total} weekly grids."
            )
            if self.listed:
                answer += " Additional fares came from individual listings."
        elif rows:
            answer += (
                "I couldn’t verify grid prices. Here are the lowest fares I saw "
                "in individual three-night round-trip listings."
            )
        else:
            answer += "I couldn’t verify any prices for these dates."
        if rows:
            answer += "\n\n" + "\n".join(
                f"- {_short_date(start)} to {_short_date(end)} — USD {price}"
                + (
                    " (listing)"
                    if self.verified and (start, end) in self.listed
                    else ""
                )
                for (start, end), price in rows[:5]
            )
            answer += "\n\nI checked a sample of dates. Other trips may be cheaper."
        result = dict(confirmed=True, more=more, summary=answer)
        if not more and len(self.verified) < total:
            result.update(
                status="error", error="Month comparison incomplete.", confirmed=False
            )
        if stopped:
            result["observation_error"] = stopped
        return result
