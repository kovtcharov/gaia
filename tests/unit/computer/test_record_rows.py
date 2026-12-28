# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""Record grounding across the Windows provider and the private app worker."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from gaia.computer import app_worker
from gaia.computer.errors import Refused
from gaia.computer.gate import TIER_CLICK, TIER_VIEW
from gaia.computer.providers.windows import controls as c
from gaia.computer.providers.windows.record_rows import bind, collect

INFO = c.WindowInfo(30, 7, "records", "Orders", "MainWindow")


def grid_provider():
    # Only the synthetic grid window exists, even on a host without user32.
    provider = c.ControlProvider()
    provider._win = Mock(spec_set=["is_window"])
    provider._win.is_window.side_effect = lambda hwnd: hwnd == INFO.hwnd
    return provider


class Grid:
    def __init__(self, *, offset=0, scale=1, header="Order ID"):
        self.cancel = c.CancelToken()
        self.live = {}
        self.buttons = []
        self.labels = []

        def add(label, x, y, width, button=False):
            n = len(self.buttons) + len(self.labels)
            item = c.Identity(
                name=label,
                control_type=c.BUTTON if button else c.TEXT,
                rect=(
                    offset + x * scale,
                    y * scale,
                    offset + (x + width) * scale,
                    (y + 24) * scale,
                ),
                patterns=frozenset({c.INVOKE}) if button else frozenset(),
                runtime_id=(0, n),
            )
            dest = self.buttons if button else self.labels
            dest.append((item, {"enabled": True, "offscreen": False}, object()))

        for i, values in enumerate(
            [
                ("Account", header, "Owner", "State"),
                ("Design", "009", "May", "New"),
                ("Design", "010", "Joe", "Done"),
                ("Design", "019", "Ravi", "New"),
            ]
        ):
            for j, label in enumerate(values):
                add(label, 30 + j * 105, 90 + i * 46, 100)
            if i:
                add("View", 460, 90 + i * 46, 80, True)
                add("Close", 560, 90 + i * 46, 80, True)

    def walk(self, hwnd, *, listing, labels_only=False):
        assert hwnd == INFO.hwnd and listing
        return self.labels if labels_only else self.buttons

    def change(self, i, **changes):
        item, state, el = self.labels[i]
        self.labels[i] = (replace(item, **changes), state, el)

    def records(self):
        return bind(self.buttons, lambda: self.labels)


@pytest.mark.parametrize("scale,offset", [(1, 0), (2, -2010), (3, 260)])
@pytest.mark.parametrize("header", ["ID", "Order ID", "SKU", "Reference"])
def test_button_is_paired_with_displayed_record_not_enumeration_order(
    scale, offset, header
):
    grid = Grid(offset=offset, scale=scale, header=header)
    grid.buttons.reverse()
    grid.labels.reverse()
    bound = grid.records()
    assert [b.record.key for b, _, _ in bound] == [
        "019",
        "019",
        "010",
        "010",
        "009",
        "009",
    ]
    assert bound[1][0].record.position == 3
    assert bound[3][0].record.fields()["Owner"] == "Joe"
    assert c.control_properties(bound[3][0], {})["record"]["fields"][header] == "010"
    assert "record" in c.CONTENT_PROPERTIES


@pytest.mark.parametrize(
    "case",
    [
        "duplicate key",
        "two keys",
        "no key",
        "password",
        "secret heading",
        "hidden",
        "incomplete",
        "overlap",
        "bad column",
        "long",
        "duplicate button",
        "blank",
    ],
)
def test_ambiguous_or_private_labels_never_establish_a_binding(case):
    grid = Grid()
    if case == "duplicate key":
        grid.change(9, name="019")
    elif case == "two keys":
        grid.change(2, name="Customer ID")
    elif case == "no key":
        grid.change(1, name="Category")
    elif case == "password":
        grid.change(10, is_password=True)
    elif case == "secret heading":
        grid.change(2, name="API Key")
    elif case == "hidden":
        grid.labels[10][1]["offscreen"] = True
    elif case == "incomplete":
        grid.labels.pop()
    elif case == "overlap":
        grid.change(8, rect=(30, 182, 141, 206))
    elif case == "bad column":
        grid.change(11, rect=(390, 182, 445, 206))
    elif case == "long":
        grid.change(15, name="x" * 97)
    elif case == "duplicate button":
        grid.buttons.append(grid.buttons[0])
    elif case == "blank":
        grid.change(10, name="")
    items = grid.records()
    assert all(not i.record for i, _, _ in items)
    assert all(c.control_properties(i, {})["unresolved_row"] for i, _, _ in items)


def test_no_extra_text_walk_for_an_ordinary_toolbar():
    grid = Grid()
    fail = Mock(side_effect=AssertionError("unexpected text read"))
    buttons = grid.buttons[:2]
    assert bind(buttons, fail) is buttons
    fail.assert_not_called()


def test_window_close_button_is_not_a_row_action():
    grid = Grid()
    close = grid.buttons[1]
    grid.buttons.insert(0, (replace(close[0], rect=(845, 0, 878, 20)), *close[1:]))
    result = grid.records()
    assert result[0][0].record is None
    assert result[2][0].record.key == "009"


@pytest.mark.parametrize(
    "change",
    ["same", "translate", "recycled", "reorder", "missing", "hidden", "rename"],
)
def test_rediscover_binding_before_input_even_with_a_cached_runtime_id(change):
    provider = grid_provider()
    before = Grid()
    gen, rows = provider._list(before, INFO)
    n, item, _ = rows[2]
    after = Grid(offset=-2050 if change == "translate" else 0)
    if change == "recycled":
        after.change(9, name="066")
    if change == "reorder":
        after.change(5, name="019")
        after.change(13, name="009")
    if change == "missing":
        after.labels.clear()
    if change == "hidden":
        after.buttons[2][1]["offscreen"] = True
    if change == "rename":
        after.change(10, name="Other")
    after.live = before.live
    if change in {"same", "translate"}:
        el, current, state = provider._locate(after, INFO.hwnd, gen, n, item)
        assert el is after.buttons[2][2] and current.record.key == "010"
        assert current.rect == after.buttons[2][0].rect and state["enabled"]
    else:
        provider._list(after, INFO)
        assert provider._table.get(INFO.hwnd, gen, n) == item
        with pytest.raises(Refused, match="order changed"):
            provider._locate(after, INFO.hwnd, gen, n, item)


def session_for(monkeypatch, grid, tier=TIER_CLICK):
    pc = Mock()
    pc.app_for.return_value = "records"
    pc.gate.tier.return_value = tier
    provider = grid_provider()
    monkeypatch.setattr(provider, "_com", lambda f: f(grid))
    pc._providers_for.return_value = [provider]

    def find(kind, term, **kwargs):
        assert kind == "control"
        items = provider._find_in(INFO, term.lower().split()[1:])
        return {"results": [row.to_dict() for row in items], "total": len(items)}

    pc.find.side_effect = find
    monkeypatch.setattr(app_worker, "simulated", lambda: False)
    monkeypatch.setattr(app_worker, "sys", Mock(platform="win32"))
    app = app_worker.AppSession(pc)
    app.apps.add("app:records")

    def dispatch(op="controls", turn=1, **fields):
        return app.dispatch(
            dict(operation=op, app="app:records", _turn=turn, **fields), object()
        )

    return dispatch, pc, provider


@pytest.mark.parametrize("outcome", ["confirmed", "uncertain", "blocked", "stale"])
def test_relisting_a_record_does_not_authorize_a_second_click(monkeypatch, outcome):
    run, pc, _ = session_for(monkeypatch, Grid())

    def button(page, name="View", key="010"):
        return next(
            r for r in page["results"] if r["address"].startswith(f"{name} / {key} [")
        )

    original = run()
    first = button(original)["address"]
    close_actions = button(original, name="Close")["actions"]
    assert close_actions
    alias = button(run())["address"]
    assert first != alias
    label = "Details   /   ID 010   ·   Joe"
    if outcome in {"uncertain", "blocked"}:
        state = "mouse release blocked" if outcome == "blocked" else "Partial click"
        pc.act.side_effect = app_worker.NotConfirmed(first, "click", "done", state)
        result = run("click", control=first)
        assert result["unconfirmed_change"]
        assert ("manually" in result["error"]) == (outcome == "blocked")
    elif outcome == "stale":
        pc.act.side_effect = Refused("Order changed before input")
        with pytest.raises(Refused, match="Order changed"):
            run("click", control=first)
        # No input was sent, so the model can re-read and recover.
        assert button(run())["actions"] == ["click"]
        return
    else:
        pc.act.return_value = {
            "confirmed": True,
            "action": "click",
            "changed": ["Details / ID 010 · Joe"],
            "visible_text": [label],
        }
        result = run("click", control=first)
        assert "visible_text" in result["note"]
        assert "keep it displayed" in result["note"]
        assert result["clicked_record"] == "010"
    page = run()
    fresh = button(page)
    assert not fresh["actions"]
    assert button(page, key="009")["actions"] == ["click"]
    assert button(page, name="Close")["actions"] == close_actions
    for ref in [first, alias, fresh["address"]]:
        with pytest.raises(Refused):
            run("click", control=ref)
    pc.act.assert_called_once()
    # A fresh request from the user can intentionally repeat the action.
    next_turn = button(run(turn=2))
    assert next_turn["actions"] == ["click"]
    pc.act.side_effect = None
    pc.act.return_value = {"confirmed": True, "action": "click"}
    assert run("click", turn=2, control=next_turn["address"])["confirmed"]
    assert pc.act.call_count == 2


@pytest.mark.parametrize("action", ["click", "press"])
def test_change_to_record_order_during_confirmation_is_not_a_retry(monkeypatch, action):
    provider = grid_provider()
    before = Grid()
    gen, rows = provider._list(before, INFO)
    n, item, _ = rows[2]
    after = Grid()
    after.change(5, name="019")
    after.change(13, name="009")
    after.live = before.live
    # The click is already on its way. Run the actual post-input rebind.
    provider._win = Mock()
    provider._win.is_window.return_value = True
    provider._win.pid.return_value = INFO.pid
    provider._win.class_name.return_value = INFO.class_name
    monkeypatch.setattr(provider, "_com", lambda work: work(after))
    monkeypatch.setattr(provider, "_pid_windows", lambda _: {INFO.hwnd})
    monkeypatch.setattr(provider, "_click_fingerprint", lambda *a, **kw: [])
    result = provider._confirm(INFO.hwnd, gen, n, item, action, "", {}, "")
    assert result["confirmed"] is False
    assert "sent" in result["detail"]


def add_heading(grid, label="Week of May 14", **changes):
    ident = replace(
        grid.labels[0][0],
        name=label,
        rect=(20, 41, 635, 82),
        runtime_id=(0, 900),
    )
    grid.labels.append(
        (replace(ident, **changes), {"enabled": True, "offscreen": False}, object())
    )


@pytest.mark.parametrize("confirmed", [True, False])
def test_label_miss_never_infers_detail_state_from_an_attempt(monkeypatch, confirmed):
    run, pc, _ = session_for(monkeypatch, Grid())
    first = run()["results"][0]["address"]
    pc.act.return_value = {
        "confirmed": True,
        "changed": ["Summary"],
        "visible_text": ["Summary ID 009"],
    }
    if not confirmed:
        pc.act.side_effect = app_worker.NotConfirmed(first, "click", "done", None)
    run("click", control=first)
    pc.find.side_effect = None
    pc.find.return_value = {
        "results": [],
        "total": 0,
        "note": "No matches.",
    }
    page = run(query="body")
    assert page["note"].startswith("No matches.")
    assert "searches controls" in page["note"]
    assert "visible_text" not in page["note"]
    assert "Summary ID" not in str(page)
    pc.find.return_value = {"results": [], "total": 0, "note": "No matches."}
    assert run(turn=2, query="body")["note"] == "No matches."


def test_generic_lookup_keeps_a_short_record_list_together(monkeypatch):
    run, pc, _ = session_for(monkeypatch, Grid())
    old_find = pc.find.side_effect

    def find(kind, term, **kwargs):
        data = old_find(kind, term, **kwargs)
        # Toolbar buttons and window chrome precede the table.
        first = data["results"][0]
        chrome = [
            dict(first, name=f"Tab {i}", address=f"control:30/3.{i}", properties={})
            for i in range(9)
        ]
        rows = chrome + data["results"]
        return {"results": rows[: kwargs["limit"]], "total": len(rows)}

    pc.find.side_effect = find
    page = run()
    assert page["visible_row_count"] == 3 and "more" not in page
    assert pc.find.call_count == 1
    assert "before" in page["note"]


def test_ordinary_controls_keep_their_original_page_budget(monkeypatch):
    run, pc, _ = session_for(monkeypatch, Grid())

    def find(kind, term, **kwargs):
        offset = kwargs["offset"]
        rows = [
            dict(
                name=f"Tab {i}",
                address=f"control:30/3.{i}",
                properties={},
                actions=["click"],
            )
            for i in range(30)
        ]
        end = offset + kwargs["limit"]
        page = {"results": rows[offset:end], "total": 30}
        if end < len(rows):
            page["more"] = f"call again with offset={end}"
        return page

    pc.find.side_effect = find
    page = run(offset=10)
    assert len(page["results"]) == 10
    assert "offset=20" in page["more"]
    assert page["total"] == 30
    assert len(run(offset=20)["results"]) == 10
    assert "more" not in run(offset=20)
    assert len(run(_record_list=True)["results"]) == 25


def test_visible_list_heading_is_shared_once_and_bound_to_the_view(monkeypatch):
    grid = Grid()
    add_heading(grid)
    run, _, provider = session_for(monkeypatch, grid)
    page = run()
    assert page["list_heading"] == "Week of May 14"
    assert str(page).count("Week of May 14") == 1
    assert run(query="May 14")["list_heading"] == "Week of May 14"
    gen, rows = provider._list(grid, INFO)
    n, item, _ = rows[2]
    grid.change(-1, name="Week of May 21")
    with pytest.raises(Refused, match="order changed"):
        provider._locate(grid, INFO.hwnd, gen, n, item)


@pytest.mark.parametrize(
    "case",
    ["distant", "field", "hidden", "narrow", "multiple", "password", "sensitive"],
)
def test_only_a_single_safe_caption_above_the_list_is_shared(monkeypatch, case):
    grid = Grid()
    add_heading(grid)
    if case == "hidden":
        grid.labels[-1][1]["offscreen"] = True
    if case == "distant":
        grid.change(-1, rect=(20, -70, 635, 30))
    if case == "field":
        grid.change(-1, control_type=c.EDIT)
    if case == "narrow":
        grid.change(-1, rect=(20, 41, 180, 82))
    if case == "multiple":
        add_heading(grid, label="Other view")
    if case == "password":
        grid.change(-1, is_password=True)
    if case == "sensitive":
        grid.change(-1, name="API Key")
    run, _, _ = session_for(monkeypatch, grid)
    page = run()
    assert "list_heading" not in page
    assert len(page["records"]) == 3


def test_one_row_per_record_and_references_bound_to_user_id(monkeypatch):
    run, pc, provider = session_for(monkeypatch, Grid())
    page = run(query="View", _record_list=True)
    assert len(page["results"]) == page["visible_row_count"] == 3
    assert "total" not in page
    assert [r["row"] for r in page["records"]] == [1, 2, 3]
    wrong = page["results"][0]["address"]
    scoped = run(turn=2, query="009", _record_id="010", _record_list=True)
    assert len(scoped["records"]) == 1
    assert scoped["records"][0]["fields"]["Owner"] == "Joe"
    assert not provider.requested_record
    assert all("010" in item["address"] for item in scoped["results"])
    with pytest.raises(Refused):
        run("click", turn=2, control=wrong)
    pc.act.assert_not_called()
    ref = scoped["results"][0]["address"]
    pc.act.return_value = {
        "action": "click",
        "confirmed": True,
        "changed": ["Details / ID 010 · Joe"],
    }
    result = run("click", turn=2, control=ref)
    assert result["clicked_record"] == "010" and "same record" in result["note"]
    pc.act.assert_called_once()


@pytest.mark.parametrize("key", ["", "009", "missing"])
def test_record_question_never_mints_an_action_reference(monkeypatch, key):
    run, pc, _ = session_for(monkeypatch, Grid())
    result = run(_record_id=key, _record_list=True, _record_read_only=True)
    assert result["results"] == []
    if key == "missing":
        assert "row_buttons" not in result
        assert result["visible_record_ids"] == ["009", "010", "019"]
    else:
        assert result["row_buttons"] == ["View", "Close"]
        assert result["records"][0]["fields"]["Owner"] == "May"
        assert result["visible_row_count"] == (1 if key else 3)
    pc.act.assert_not_called()


def test_declined_row_actions_cannot_be_chosen_by_reusing_a_reference(monkeypatch):
    run, pc, _ = session_for(monkeypatch, Grid())
    first = run(_record_list=True)
    close = next(r["address"] for r in first["results"] if "Close /" in r["address"])
    scope = {"_record_excluded_actions": ["send", "close"]}
    visible = run(_record_list=True, **scope)
    assert visible["records"] == first["records"]
    assert len(visible["results"]) == 3
    assert all(r["address"].startswith("View /") for r in visible["results"])
    with pytest.raises(Refused, match="ruled out"):
        run("click", control=close, **scope)
    pc.act.assert_not_called()
    pc.act.return_value = {"action": "click", "confirmed": True}
    picked = run("click", control=visible["results"][0]["address"], **scope)
    assert picked["clicked_record"] == "009"
    pc.act.assert_called_once()


@pytest.mark.parametrize("operation", ["click", "press"])
def test_leave_one_record_open_preserves_selection_until_next_turn(
    monkeypatch, operation
):
    grid = Grid()
    if operation == "press":
        grid.buttons = [
            (replace(b, patterns=frozenset({c.INVOKE, c.SELECT})), state, el)
            for b, state, el in grid.buttons
        ]
    run, pc, _ = session_for(monkeypatch, grid)
    before = run()["results"]
    target, other = [
        next(row["address"] for row in before if row["address"].startswith(prefix))
        for prefix in ("View / 010 ", "View / 009 ")
    ]
    pc.act.return_value = {
        "confirmed": True,
        "visible_text": ["Details / ID 010 · Joe"],
    }
    receipt = run(operation, control=target, _record_keep_open=True)
    assert (
        receipt["pressed_record" if operation == "press" else "clicked_record"] == "010"
    )
    assert "Opened ID 010" in receipt["note"]
    with pytest.raises(Refused, match="ID 010 was already opened"):
        run(operation, control=other)
    after = run()
    assert "ID 010" in after["note"]
    assert after["records"] and after["results"]
    assert not any(row["actions"] for row in after["results"])
    second = next(r for r in after["results"] if r["address"].startswith("View / 009 "))
    with pytest.raises(Refused, match="ID 010 was already opened"):
        run(operation, control=second["address"], _record_keep_open=False)
    pc.act.assert_called_once()
    assert any(row["actions"] for row in run(turn=2)["results"])


@pytest.mark.parametrize("field", ["visible_text", "changed"])
@pytest.mark.parametrize(
    "verb,receipt",
    [
        ("View", "Details / ID 0101 · Joe"),
        ("View", "Total 010"),
        ("Edit", "Details / ID 010 · Joe"),
        ("View", "Could not open ID 010"),
        ("View", "Access denied for ID 010"),
        ("View", "ID 010"),
    ],
)
def test_keep_open_requires_a_view_action_and_exact_detail_evidence(
    monkeypatch, verb, receipt, field
):
    grid = Grid()
    grid.buttons = [
        (replace(b, name="Edit") if b.name == "Close" else b, state, elem)
        for b, state, elem in grid.buttons
    ]
    run, pc, _ = session_for(monkeypatch, grid)
    target = next(
        row["address"]
        for row in run()["results"]
        if row["address"].startswith(f"{verb} / 010 ")
    )
    pc.act.return_value = {"confirmed": True, field: [receipt]}
    result = run("click", control=target, _record_keep_open=True)
    assert "Opened ID" not in result.get("note", "")
    assert any(
        row["actions"]
        for row in run()["results"]
        if row["address"].startswith("View / 009 ")
    )


def test_literal_button_applies_to_discovery_and_old_references(monkeypatch):
    grid = Grid()
    grid.buttons = [
        (replace(b, name="Edit") if b.name == "Close" else b, state, elem)
        for b, state, elem in grid.buttons
    ]
    run, pc, _ = session_for(monkeypatch, grid)
    first = run()["results"]
    scope = {
        "_record_button": "view",
        "_record_id": "010",
        "_record_excluded_actions": ["send"],
    }
    listed = run(query="Edit", **scope)["results"]
    assert len(listed) == 1
    assert listed[0]["address"].startswith("View / 010 ")
    for name in ("View / 009 ", "Edit / 010 "):
        ref = next(a["address"] for a in first if a["address"].startswith(name))
        with pytest.raises(Refused):
            run("click", control=ref, **scope)
    pc.act.assert_not_called()
    pc.act.return_value = {"action": "click", "confirmed": True}
    assert (
        run("click", control=listed[0]["address"], **scope)["clicked_record"] == "010"
    )
    pc.act.assert_called_once()


@pytest.mark.parametrize(
    "text", ["ID 010 West · Joe", "Total 010", "ID 010+1", "ID 010.01"]
)
def test_partial_key_or_quantity_is_not_a_detail_receipt(monkeypatch, text):
    run, pc, _ = session_for(monkeypatch, Grid())
    ref = run(_record_id="010")["results"][0]["address"]
    pc.act.return_value = {
        "action": "click",
        "confirmed": True,
        "visible_text": [text],
        "changed": [text],
    }
    receipt = run("click", control=ref)
    assert receipt["clicked_record"] == "010" and "note" not in receipt


@pytest.mark.parametrize("scale", [1, 2])
def test_aligned_buttons_in_a_distant_pane_do_not_own_the_rows(monkeypatch, scale):
    grid = Grid(scale=scale)
    grid.buttons = [
        (replace(b, rect=(x + 600 * scale, y, right + 600 * scale, bottom)), state, el)
        for b, state, el in grid.buttons
        for x, y, right, bottom in [b.rect]
    ]
    run, pc, _ = session_for(monkeypatch, grid)
    page = run(_record_id="010", _record_list=True)
    assert page["results"] == []
    assert "records" not in page
    pc.act.assert_not_called()


def test_extra_buttons_in_distant_pane_can_begin_below_the_first_row(monkeypatch):
    grid = Grid()
    for i, (button, state, _) in enumerate(grid.buttons[2::2]):
        extra = replace(
            button,
            name="Edit",
            rect=(1300, button.rect[1], 1380, button.rect[3]),
            runtime_id=(6, i),
        )
        grid.buttons.append((extra, state.copy(), object()))
    run, pc, _ = session_for(monkeypatch, grid)
    page = run(_record_id="010", _record_list=True)
    assert page["results"] == [] and "records" not in page
    pc.act.assert_not_called()


def test_no_action_left_still_reports_a_matching_record(monkeypatch):
    run, pc, _ = session_for(monkeypatch, Grid())
    visible = run(_record_id="010", _record_excluded_actions=["view", "close"])
    assert visible["results"] == []
    assert visible["visible_row_count"] == 1
    assert visible["records"][0]["fields"]["Owner"] == "Joe"
    pc.act.assert_not_called()


def test_declined_verbs_apply_to_the_label_not_a_substring():
    scope = {"_record_excluded_actions": ["send", "close"]}
    for label in ("SEND now", "&Close", "Close…"):
        assert app_worker._excluded_record_action(label, scope)
    for label in ("Sender", "Closed", "View sent mail", "View / Close"):
        assert not app_worker._excluded_record_action(label, scope)


def test_missing_id_has_no_control_and_no_unrelated_fields(monkeypatch):
    run, pc, _ = session_for(monkeypatch, Grid())
    page = run(_record_id="01", _record_list=True)
    assert page["visible_record_ids"] == ["009", "010", "019"]
    assert page["results"] == [] and "Joe" not in str(page)
    pc.act.assert_not_called()


def test_record_must_not_enable_input_in_view_only_apps(monkeypatch):
    run, pc, _ = session_for(monkeypatch, Grid(), TIER_VIEW)
    page = run(_record_id="010", _record_list=True)
    assert not any(r["actions"] for r in page["results"])
    with pytest.raises(Refused):
        run("click", control=page["results"][0]["address"])
    pc.act.assert_not_called()


def test_duplicate_ids_leave_repeated_buttons_unavailable(monkeypatch):
    grid = Grid()
    grid.change(5, name="010")
    run, pc, _ = session_for(monkeypatch, grid)
    page = run(query="View", _record_id="010", _record_list=True)
    assert page["results"] == [] and page["coverage"] == "unverified_records"
    assert "unique" in page["note"]
    pc.act.assert_not_called()


@pytest.mark.parametrize("variant", ["single", "capped", "incomplete", "empty"])
def test_unbound_id_never_exposes_callable_neighbors(monkeypatch, variant):
    grid = Grid()
    if variant == "single":
        grid.buttons = grid.buttons[:2]
        grid.labels = grid.labels[:8]
    elif variant == "capped":
        b, state, el = grid.buttons[0]
        for i in range(len(grid.buttons), c.MAX_CONTROLS_PER_WINDOW):
            grid.buttons.append(
                (replace(b, runtime_id=(99, i), name=f"Extra {i}"), state, el)
            )
    elif variant == "incomplete":
        grid.labels.pop()
    else:
        grid.buttons.clear()
    run, pc, _ = session_for(monkeypatch, grid)
    result = run(_record_id="025", _record_list=True)
    assert result["results"] == []
    assert result["coverage"] == "unverified_records"
    assert "visible_record_ids" not in result
    assert "more" not in result and "total" not in result
    if variant == "capped":
        page = run(_record_list=True, query="View")
        assert page["results"] and not any(r["actions"] for r in page["results"])
    pc.act.assert_not_called()


def test_id_scoped_input_requires_matching_current_binding(monkeypatch):
    grid = Grid()
    run, pc, _ = session_for(monkeypatch, grid)
    first = run(query="View", _record_id="009")["results"][0]["address"]
    with pytest.raises(Refused, match="verified control"):
        run("click", control=first, _record_id="010")
    grid.buttons = grid.buttons[:2]
    unbound = run(query="View")["results"][0]["address"]
    with pytest.raises(Refused, match="verified control"):
        run("click", control=unbound, _record_id="009")
    pc.act.assert_not_called()


@pytest.mark.parametrize("gap", [0, 10, 60, 175])
@pytest.mark.parametrize("duplicate", [False, True])
def test_buttonless_last_record_is_detected_under_a_narrow_id_header(duplicate, gap):
    grid = Grid(header="ID")
    grid.change(1, rect=(135, 90, 155, 114))
    if duplicate:
        grid.change(13, name="009")
    for i in range(12, 16):
        left, top, right, bottom = grid.labels[i][0].rect
        grid.change(i, rect=(left, top + gap, right, bottom + gap))
    del grid.buttons[-2:]
    assert all(b.repeated_button and not b.record for b, _, _ in grid.records())


def test_a_single_footer_well_below_the_list_does_not_look_like_a_record():
    grid = Grid()
    footer, state, el = grid.labels[-3]
    grid.labels.append(
        (replace(footer, name="Page 1", rect=(135, 450, 235, 474)), state, el)
    )
    assert all(b.record for b, _, _ in grid.records())


def test_recheck_refuses_another_matching_id_across_a_large_gap():
    grid = Grid()
    provider = grid_provider()
    gen, rows = provider._list(grid, INFO)
    index, item, _ = rows[0]
    for cell, state, el in grid.labels[4:8]:
        left, top, right, bottom = cell.rect
        grid.labels.append(
            (replace(cell, rect=(left, top + 260, right, bottom + 260)), state, el)
        )
    with pytest.raises(Refused):
        provider._locate(grid, INFO.hwnd, gen, index, item)


@pytest.mark.parametrize(
    "key", ["009 West", "009 Équipe", "009 West Unit", "009 IN-2", "009 Isère"]
)
def test_missing_compound_id_must_not_select_its_visible_prefix(monkeypatch, key):
    run, pc, _ = session_for(monkeypatch, Grid())
    page = run(query="View", _record_id=key)
    assert not page["results"]
    assert "009" in page["visible_record_ids"]
    assert "not found" in page["note"]
    pc.act.assert_not_called()


def test_part_of_a_longer_id_must_not_select_the_shorter_row(monkeypatch):
    grid = Grid()
    grid.change(13, name="009 West")
    run, pc, provider = session_for(monkeypatch, grid)
    with pytest.raises(Refused, match="complete ID"):
        run(query="View", _record_id="009", _record_may_continue=True)
    assert not provider.requested_record and not provider.record_may_continue
    pc.act.assert_not_called()
    for key in ("009 West", "009"):
        page = run(query="View", _record_id=key)
        assert [r["fields"]["Order ID"] for r in page["records"]] == [key]
        assert len(page["results"]) == 2
        assert {r["row"] for r in page["results"]} == {page["records"][0]["row"]}
        assert all(f" / {key} [" in r["address"] for r in page["results"])
    assert run(query="View", _record_id="010", _record_may_continue=True)["results"]


def test_recheck_stops_when_the_live_view_grew_beyond_the_walk_budget():
    grid = Grid()
    provider = grid_provider()
    gen, rows = provider._list(grid, INFO)
    n, item, _ = rows[0]
    grid.buttons.extend([grid.buttons[0]] * c.MAX_CONTROLS_PER_WINDOW)
    with pytest.raises(Refused, match="Too many controls"):
        provider._locate(grid, INFO.hwnd, gen, n, item)


def test_pagination_and_window_boundaries():
    props = c.control_properties(Grid().records()[0][0], {})
    item = {"address": "control:30/1.1", "properties": props}
    page = {"results": [item], "total": 3, "more": "2 more, offset=1"}
    collect(page, "019")
    assert "offset=1" in page["more"] and "next page" in page["note"]
    assert not page["results"]
    with pytest.raises(Refused, match="one window"):
        collect({"results": [item, dict(item, address="control:40/1.1")]}, "")


@pytest.mark.parametrize("x", [-190, 450])
def test_columns_on_either_side_of_the_actions(monkeypatch, x):
    grid = Grid()
    for i, (b, state, el) in enumerate(grid.buttons):
        left = x + i % 2 * 100
        grid.buttons[i] = (
            replace(b, rect=(left, b.rect[1], left + 80, b.rect[3])),
            state,
            el,
        )
    grid.buttons.reverse()
    run, _, _ = session_for(monkeypatch, grid)
    page = run(_record_list=True)
    assert page["visible_row_count"] == 3
    assert len(page["results"]) == 6
    assert {
        "field": "State",
        "value": "New",
        "count": 2,
        "keys_in_order": ["009", "019"],
    } in page["visible_groups"]


@pytest.mark.parametrize("row", range(3))
def test_missing_button_lane_does_not_silently_drop_an_ordinal(row):
    grid = Grid()
    del grid.buttons[row * 2 : row * 2 + 2]
    assert not any(b.record for b, _, _ in grid.records())


def test_disabled_rows_count_but_cannot_be_activated(monkeypatch):
    grid = Grid()
    for _, state, _ in grid.buttons[2:4]:
        state["enabled"] = False
    run, pc, _ = session_for(monkeypatch, grid)
    page = run(_record_list=True)
    assert page["visible_row_count"] == 3
    row = [r for r in page["results"] if r["row"] == 2]
    assert len(row) == 2 and all(not r["actions"] for r in row)
    with pytest.raises(Refused):
        run("click", control=row[0]["address"])
    pc.act.assert_not_called()


def test_stale_click_alias_is_one_use_even_if_no_details_appeared(monkeypatch):
    run, pc, _ = session_for(monkeypatch, Grid())
    first = run(query="View", _record_id="009")["results"][0]["address"]
    second = run(query="View", _record_id="009")["results"][0]["address"]
    assert first != second
    pc.act.return_value = {
        "action": "click",
        "confirmed": True,
        "changed": ["Details / ID 0099"],
    }
    result = run("click", control=first)
    assert "note" not in result
    for alias in (first, second):
        with pytest.raises(Refused):
            run("click", control=alias)
    pc.act.assert_called_once()


def test_partial_pages_never_claim_full_groups():
    rows = [
        {"address": "control:30/1.1", "properties": c.control_properties(b, {})}
        for b, _, _ in Grid().records()
    ]
    for offset in (0, 2):
        page = (
            {"results": rows[:4], "total": 6, "more": "offset=4"}
            if not offset
            else {"results": rows[2:], "total": 6}
        )
        collect(page, "", offset)
        assert page["visible_row_count"] == 2
        assert "visible_groups" not in page
        assert "total" not in page


def test_visible_headers_and_safe_key_are_required():
    for index, changes in [
        (0, dict(rect=(30, 90, 200, 114))),
        (5, dict(name="009 [fake]")),
        (5, dict(name="009 ")),
    ]:
        grid = Grid()
        grid.change(index, **changes)
        assert not any(b.record for b, _, _ in grid.records())


@pytest.mark.parametrize(
    "case", ["disabled", "replaced", "interrupt", "cancel", "preview"]
)
def test_record_disappears_on_a_second_hit_test(monkeypatch, case):
    grid = Grid()
    run, pc, provider = session_for(monkeypatch, grid)
    gen, rows = provider._list(grid, INFO)
    n, button, _ = rows[0]
    page = run()
    selected = next(
        r["address"]
        for r in page["results"]
        if r["address"].startswith(f"View / {button.record.key} [")
    )
    grid.auto, grid.U = Mock(), Mock()
    grid.auto.CompareElements.side_effect = lambda a, b: a is b
    grid.auto.ControlViewWalker.GetParentElement.return_value = None
    grid.auto.ElementFromPoint.side_effect = [object(), grid.buttons[0][2]]
    win = provider._win = Mock()
    win.foreground.return_value = INFO.hwnd
    provider._pointer = Mock()
    provider.focus_window = Mock(return_value=True)
    provider._pid_windows = Mock(return_value=set())
    provider._click_fingerprint = Mock(return_value=())
    waits = []
    stale = False
    original_walk = grid.walk

    def walk(*args, **kwargs):
        nonlocal stale
        if waits and (case != "preview" or provider._pointer.show.called):
            stale = True
            if case == "replaced":
                grid.change(5, name="058")
            else:
                grid.buttons[0][1]["enabled"] = False
        return original_walk(*args, **kwargs)

    def check():
        if stale and case == "interrupt":
            raise c.UserInterrupted("User input")
        if stale and case == "cancel":
            raise c.Cancelled()

    grid.walk = walk
    monkeypatch.setattr(c.time, "sleep", waits.append)
    monkeypatch.setattr(c, "_wait_for_preview", lambda _: None)
    monkeypatch.setattr(c, "_click_samples", lambda *args: ())
    pc.act.side_effect = lambda *a, **kw: provider._click(
        INFO.hwnd, gen, n, button, c.Risk.REVERSIBLE, (123, check)
    )
    if case in ("interrupt", "cancel"):
        expected = c.UserInterrupted if case == "interrupt" else c.Cancelled
        with pytest.raises(expected):
            run("click", control=selected)
    else:
        with pytest.raises(c.UnverifiedTarget) as raised:
            run("click", control=selected)
        result = app_worker._worker_error(raised.value)
        assert result["needs_attention"] == "unverified_target"
        assert result["executed"] is False
        assert "order changed" in result["error"]
    assert stale and waits == [0.12]
    win.click.assert_not_called()


def test_bound_control_is_rechecked_when_it_becomes_disabled():
    grid = Grid()
    provider = grid_provider()
    gen, rows = provider._list(grid, INFO)
    n, button, _ = rows[0]
    grid.buttons[0][1]["enabled"] = False
    with pytest.raises(Refused):
        provider._locate(grid, INFO.hwnd, gen, n, button)


def test_large_list_has_no_partial_bindings():
    grid = Grid()
    fail = Mock(side_effect=AssertionError("no walk for oversized lists"))
    rows = bind(grid.buttons * 34, fail)
    assert all(b.repeated_button and not b.record for b, _, _ in rows)
    fail.assert_not_called()


def test_requested_record_does_not_leak_after_a_failed_lookup(monkeypatch):
    run, pc, provider = session_for(monkeypatch, Grid())
    pc.find.side_effect = Refused("Window was closed")
    with pytest.raises(Refused):
        run(_record_id="010")
    assert not provider.requested_record
