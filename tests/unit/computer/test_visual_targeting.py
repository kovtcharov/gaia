# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise the image path with deterministic OCR responses."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from gaia.computer.errors import ComputerError
from gaia.computer.providers.windows import icons, visual


@pytest.mark.parametrize(
    "change", ["pixel", "origin", "window", "name", "menu", "size", "mode"]
)
def test_label_preview_reuses_only_identical_frames(monkeypatch, change):
    target = visual.Label("Preview", (5, 5, 16, 16), True)
    recognize = Mock(side_effect=[target, ComputerError("ambiguous"), None, target])
    monkeypatch.setattr(visual, "read", recognize)
    image = Image.new("RGB", (200, 100))
    preview = visual.LabelPreview()
    args = [4, image, (-400, 0), "Preview", False]
    assert preview.locate(*args) == target
    args[1] = image.copy()
    assert preview.locate(*args) == target
    assert recognize.call_count == 1
    if change == "pixel":
        args[1].putpixel((199, 99), (0, 0, 1))
    elif change == "origin":
        args[2] = (0, 0)
    elif change == "window":
        args[0] += 1
    elif change == "name":
        args[3] = "Other"
    elif change == "menu":
        args[4] = True
    elif change == "size":
        args[1] = image.resize((100, 200))
    else:
        args[1] = image.convert("RGBA")
    with pytest.raises(ComputerError, match="ambiguous"):
        preview.locate(*args)
    assert preview.locate(*args) is None
    assert preview.locate(*args) == target
    assert recognize.call_count == 4


def test_label_preview_never_reuses_partial_or_cross_action_match(monkeypatch):
    partial = visual.Label("Preview", (5, 5, 16, 16), False)
    exact = visual.Label("Preview", partial.rect, True)
    recognize = Mock(side_effect=[partial, exact, None])
    monkeypatch.setattr(visual, "read", recognize)
    preview = visual.LabelPreview()
    args = (4, Image.new("RGB", (20, 20)), (0, 0), "Preview", False)
    assert preview.locate(*args) is partial
    assert preview.locate(*args) is exact
    assert visual.LabelPreview().locate(*args) is None


@pytest.mark.parametrize(
    "case",
    [
        "heading",
        "trail",
        "unchanged",
        "old",
        "overlap",
        "sentence",
        "duplicate",
        "resize",
    ],
)
def test_menu_selection_needs_new_evidence(monkeypatch, case):
    origin = (-400, 80)
    before = Image.new("RGB", (320, 160))
    after = before.copy()
    x = 24 if case == "overlap" else 190
    if case != "old":
        after.paste("white", (20, 40, 70, 52))
    if case != "unchanged":
        after.paste("white", (x, 40, x + 50, 52))
    if case == "resize":
        after = after.resize((360, 170))

    def token(text, left):
        return text, SimpleNamespace(x=left, y=40, width=50, height=12)

    line = [token("Preview", x)]
    if case in ("trail", "sentence"):
        line = [
            token("Document", 10),
            token(">" if case == "trail" else "in", 90),
        ] + line
    lines = [line, line] if case == "duplicate" else [line]
    if case == "trail":
        lines.append([token("Preview", 70), token("options", 130)])
    monkeypatch.setattr(visual, "_lines", lambda image: (lines, image.size))

    def read():
        return visual.menu_selection(
            before, after, origin, (-380, 120, -330, 132), "Preview"
        )

    if case == "duplicate":
        with pytest.raises(ComputerError, match="More than one"):
            read()
    elif case in ("heading", "trail"):
        assert read().rect == (-210, 120, -160, 132)
    else:
        assert read() is None


def test_only_close_lowercase_fragments_in_isolated_column_are_joined():
    image = Image.new("RGB", (200, 40))
    line = [
        (word, SimpleNamespace(x=x, y=2, width=30, height=20))
        for x, word in [(0, "Sub"), (33, "divide"), (70, "all"), (102, "Edges")]
    ]
    for column, expected in [
        (True, "Subdivide all Edges"),
        (False, "Sub divide all Edges"),
    ]:
        result = list(
            visual._short_labels(image, (0, 0), [line], image.size, column=column)
        )
        assert result[0].text == expected


@pytest.mark.parametrize("side", [-1, 1])
def test_drawn_submenu_uses_changed_column_on_either_side(monkeypatch, side):
    origin = (-600, 120)
    point = (-300, 165)
    start = point[0] + 210 * side
    names = ["Entry " + chr(65 + i) for i in range(18)]
    rows = [
        visual.Label(name, (start, y, start + 60, y + 12), True)
        for name, y in zip(names, range(140, 500, 20))
    ]
    initial = rows[1:5] + rows[6:16]
    image = Image.new("RGB", (600, 500), "black")
    old = Image.new("RGB", image.size, "white")

    def refine(area, offset, *, menu, column):
        assert menu and column and offset[0] == start - 4
        assert area.width < image.width
        return rows[:3] + rows[4:]

    monkeypatch.setattr(visual, "overview", refine)
    assert visual.submenu_column([], initial, point, image, origin, old) == tuple(rows)
    assert not visual.submenu_column([], initial, point, image, origin, image)
    assert not visual.submenu_column(rows, initial, point, image, origin, old)


@pytest.mark.parametrize(
    "case", ["match", "missing", "duplicate", "moved", "gone", "changed", "takeover"]
)
def test_submenu_requires_stable_row_and_child(monkeypatch, case):
    from gaia.computer.providers.windows import controls

    monkeypatch.setattr(controls.time, "sleep", lambda _: None)
    provider = Mock()
    win = provider.win
    win.root.return_value = 2
    win.hover_button.side_effect = lambda hwnd, point, check: check() or 42
    win.top_windows.side_effect = [[2]] + [[2, 3]] * 6
    row = visual.Label("Layout", (20, 10, 120, 30), True)
    rows = [row] * (2 if case == "duplicate" else 1)
    choices = [
        visual.Label(text, (130, y, 210, y + 14), True)
        for text, y in zip(["Page", "Spread", "Book"], [15, 45, 75])
    ]
    surface = (2, (10, 5, 120, 130))
    parent = (surface, [] if case == "moved" else rows, None, Mock())
    reads = [
        (
            (3, (120, 10 + (i if case == "changed" else 0), 100, 90)),
            choices,
            None,
            Mock(),
        )
        for i in range(6)
    ]
    provider._menu_frame.side_effect = [parent] + reads
    if case == "gone":
        win.top_windows.side_effect = [[2]] * 7
    if case == "takeover":
        provider.input_guard.check_since.side_effect = [None, ComputerError("handoff")]

    def read():
        return controls.ControlProvider._read_submenu(
            provider,
            1,
            (0, 0, 400, 400),
            (10, 10),
            set(),
            surface,
            rows,
            rows,
            41,
            "Other" if case == "missing" else "Layout",
        )

    if case == "takeover":
        with pytest.raises(ComputerError, match="handoff"):
            read()
        provider._pointer.acknowledge_hover.assert_not_called()
    elif case == "match":
        result = read()
        assert result[1] == tuple(choices)
        result[3]()
        provider.input_guard.check_since.assert_called_with(42)
        win.hover_button.assert_called_once()
        assert win.hover_button.call_args.args[1] == (104, 20)
    else:
        assert read() is None
        assert win.hover_button.call_count == int(case in {"gone", "changed"})
    win.click.assert_not_called()


@pytest.mark.parametrize(
    "case", ["match", "hidden", "moved", "wrong", "duplicate", "sensitive"]
)
def test_popup_pairs_visible_text_with_one_native_menu_row(case):
    from gaia.computer.providers.windows import controls

    ui = Mock()
    items = []
    rows = []
    for i, (glyph, name) in enumerate(
        [
            ("Q ", "Zoom"),
            ("", "Gridlines"),
            ("V ", "Status bar"),
            ("L'A ", "Full screen"),
        ]
    ):
        y = 130 + 28 * i
        item = controls.Identity(
            name=name,
            control_type=controls.MENUITEM,
            rect=(108, y, 310, y + 28),
            is_password=case == "sensitive",
        )
        items.append((item, {"offscreen": case == "hidden"}, None))
        if case == "moved":
            y += 160
        text = "Wrong" if case == "wrong" else glyph + name
        rows.append(
            visual.Label(text, (130 if glyph else 160, y + 6, 274, y + 18), False)
        )
    ui.walk.return_value = items
    if case == "duplicate":
        rows *= 2
    found = controls.ControlProvider._popup_labels(ui, 17, rows)
    if case == "match":
        receipt = visual.new_label_column([], found, (125, 115))
        assert [r.text for r in receipt] == [
            "Zoom",
            "Gridlines",
            "Status bar",
            "Full screen",
        ]
    else:
        assert not found


@pytest.mark.parametrize("case", ["matching", "open", "different", "unreadable"])
def test_merged_menu_matches_one_closed_native_control(monkeypatch, case):
    from gaia.computer.providers.windows import controls

    provider = Mock(label_preview=visual.LabelPreview())
    frame = Image.new("RGB", (800, 600))
    provider._capture_window.return_value = (frame, (0, 0), Mock())
    info = SimpleNamespace(hwnd=7, class_name="Editor", app="studio")
    peer = controls.Identity(
        name="View",
        runtime_id=(7, 4),
        rect=(50, 30, 100, 60) if case != "different" else (110, 30, 160, 60),
    )
    provider._menu_peer.return_value = peer, case == "open", Mock()
    label = visual.Label("View", (64, 36, 86, 48), False)
    monkeypatch.setattr(visual, "read", Mock(return_value=label))
    zoom = Mock(return_value=None if case == "unreadable" else label)
    monkeypatch.setattr(visual, "read_small_label", zoom)
    result = controls.ControlProvider._visual_match(
        provider, info, "View", menu_root=True, ui=Mock()
    )
    zoom.assert_called_once_with(frame, (0, 0), peer.rect, "View")
    if case == "matching":
        assert result.menu_open is False
        assert result.rect == peer.rect
        assert result.runtime_id == peer.runtime_id
    else:
        assert result is None


def test_punctuation_only_allowed_for_menu_receipts(monkeypatch):
    image = Image.new("RGB", (300, 630))
    names = ["What's This?", "User Guides", "Check for Updates...", "Details…"]
    names += ["Option " + chr(65 + i) for i in range(14)]
    rows = [line(name, 40, 10 + 28 * i) for i, name in enumerate(names)]
    rows.append(line("Shift+Esc", 180, 38))
    monkeypatch.setattr(visual, "_lines", lambda crop: (rows, crop.size))
    origin = (-180, 45)
    assert not any("?" in row.text for row in visual.overview(image, origin))
    labels = visual.nearby_labels(image, origin, origin, popup=True)
    result = visual.new_label_column([], labels, origin)
    assert [label.text for label in result] == names[:16]
    assert result[-1].rect[1] > origin[1] + 320


@pytest.mark.parametrize("ink", [True, False])
def test_word_gap_requires_ink_inside_the_gap(ink):
    image = Image.new("RGB", (110, 55), "white")
    if ink:
        ImageDraw.Draw(image).rectangle((43, 24, 47, 30), fill="black")
    row = line("Report", 20) + line("Bug", 52)
    label = next(visual._short_labels(image, (-80, 16), [row], image.size, menu=True))
    assert label.missing_at == int(ink)
    assert not next(visual._short_labels(image, (0, 0), [row], image.size)).missing_at


@pytest.mark.parametrize(
    "reply",
    [
        "Report a Bug",
        "Report a File",
        "Report Bug",
        "Report a new Bug",
        "a Report Bug",
        None,
    ],
)
def test_menu_gap_only_inserts_one_word_at_observed_position(monkeypatch, reply):
    image = Image.new("RGB", (110, 55))
    label = visual.Label("Report Bug", (-60, 36, -8, 48), False, missing_at=1)
    reader = Mock(return_value=reply)
    monkeypatch.setattr(icons, "_read_image", reader)
    if reply == "Report a Bug":
        assert visual.read_menu_gap(image, (-80, 16), label) == reply
    else:
        with pytest.raises(ComputerError, match="missing word"):
            visual.read_menu_gap(image, (-80, 16), label)
    assert reader.call_count == 1
    assert reader.call_args.args[0].size == (124, 44)


@pytest.mark.parametrize(
    "case",
    ["stable", "slow", "transient", "old", "far", "ambiguous", "secret", "stale"],
)
def test_label_click_reads_one_stable_new_group(monkeypatch, case):
    from gaia.computer.model import Risk
    from gaia.computer.providers.windows import controls

    monkeypatch.setattr(controls.time, "sleep", Mock())
    provider = Mock()
    provider.win.foreground.return_value = 10
    provider.win.class_name.return_value = "Canvas"
    provider.win.pid.return_value = 5
    provider._table.owner.return_value = (5, "Canvas")
    provider._com.side_effect = lambda fn: fn(Mock())
    provider.expected_visual_label = None
    provider.observe_label = True
    provider.win.top_windows.return_value = []
    provider.win.window_frame.return_value = (-600, 50, 600, 400)
    provider._menu_frame.side_effect = (
        lambda *args: controls.ControlProvider._menu_frame(provider, *args)
    )
    item = controls.Identity(
        name="Options",
        visual=True,
        rect=(-120, 100, -60, 112),
        visual_frame=(-600, 50, 600, 400),
    )
    provider._fresh_or_refuse.return_value = (None, item, {})
    frame = Image.new("RGB", (600, 400))
    monkeypatch.setattr(visual, "capture", lambda hwnd: (frame, (-600, 50)))
    initial = [visual.Label("Options", item.rect, True)]
    names = ["Page", "Password" if case == "secret" else "Spread", "Book"]
    choices = []
    for x in ([-160, -70] if case == "ambiguous" else [-355 if case == "far" else -90]):
        for n, name in enumerate(names):
            y = 130 + n * 20
            choices.append(visual.Label(name, (x, y, x + 40, y + 12), True))
    baseline = initial + choices if case == "old" else initial
    samples = [choices] * 4
    if case == "slow":
        samples[0] = []
    if case == "transient":
        samples[1::2] = [[], []]
    reader = Mock(side_effect=[[] if case == "stale" else baseline] + samples)
    monkeypatch.setattr(visual, "overview", reader)

    def click():
        return controls.ControlProvider._visual_click(
            provider, 10, 1, 1, item, Risk.REVERSIBLE, None
        )

    if case == "stale":
        with pytest.raises(ComputerError, match="Did not click"):
            click()
        provider.win.click.assert_not_called()
        return
    result = click()
    provider.win.click.assert_called_once()
    assert result["confirmed"] == (case in {"stable", "slow"})
    assert result.get("new_labels") == (names if result["confirmed"] else None)
    assert reader.call_args.args[1] == (-410, 50)


@pytest.mark.parametrize(
    "case", ["new", "existing", "two", "owner", "moved", "far", "focus", "other-pid"]
)
def test_menu_frame_reads_only_new_owned_popup(monkeypatch, case):
    from gaia.computer.providers.windows import controls

    provider = Mock()
    win = provider.win
    win.top_windows.return_value = [2, 3] if case == "two" else [2]
    win.foreground.return_value = 3 if case == "focus" else 1
    win.owner.return_value = 3 if case == "owner" else 1
    win.pid.side_effect = lambda h: 8 if h == 2 and case == "other-pid" else 7
    win.class_name.return_value = "Canvas"
    provider._table.owner.return_value = (7, "Canvas")
    parent = (-600, 50, 600, 400)
    popup = (-500 if case == "far" else -110, 110, 110, 150)
    win.window_frame.side_effect = lambda h: parent if h == 1 else popup

    def capture(hwnd):
        x, y, w, h = parent if hwnd == 1 else popup
        if case == "moved":
            x += 2
        return Image.new("RGB", (w, h)), (x, y)

    read = Mock(side_effect=capture)
    monkeypatch.setattr(visual, "capture", read)
    monkeypatch.setattr(visual, "nearby_labels", Mock(return_value=[]))
    existing = {2} if case == "existing" else set()

    def observe():
        return controls.ControlProvider._menu_frame(
            provider, 1, (-90, 100), existing, parent
        )

    if case in {"new", "existing"}:
        observe()
        read.assert_called_once_with(1 if case == "existing" else 2)
    else:
        with pytest.raises(ComputerError):
            observe()
        if case != "moved":
            read.assert_not_called()


@pytest.mark.parametrize("case", ["paint", "blank", "lost", "denied"])
def test_menu_waits_only_for_the_same_painting_popup(monkeypatch, case):
    from gaia.computer.providers.windows import controls
    from gaia.computer.providers.windows.windows import BlankWindowFrame

    provider = Mock()
    win = provider.win
    win.top_windows.return_value = [2]
    win.foreground.return_value = 1
    win.pid.return_value = 7
    win.owner.return_value = 1
    win.class_name.return_value = "Editor"
    provider._table.owner.return_value = (7, "Editor")
    parent = (0, 0, 800, 600)
    win.window_frame.side_effect = lambda h: parent if h == 1 else (50, 60, 180, 190)
    first = ComputerError("denied") if case == "denied" else BlankWindowFrame("blank")
    final = (Image.new("RGB", (180, 190)), (50, 60))
    capture = Mock(side_effect=[first] * 3 if case == "blank" else [first, final])
    monkeypatch.setattr(visual, "capture", capture)
    monkeypatch.setattr(visual, "nearby_labels", Mock(return_value=[]))

    def wait(_):
        if case == "lost":
            win.owner.return_value = 4

    monkeypatch.setattr(controls.time, "sleep", wait)

    def observe():
        return controls.ControlProvider._menu_frame(
            provider, 1, (60, 52), set(), parent
        )

    if case == "paint":
        observe()
        assert capture.call_count == 2
    else:
        with pytest.raises(ComputerError):
            observe()
        assert capture.call_count == (3 if case == "blank" else 1)
    win.click.assert_not_called()


@pytest.mark.parametrize(
    "question,screen,width,edge",
    [
        ("What font size is shown in the right sidebar?", False, 512, "right"),
        ("What is in the left side panel of LibreOffice Writer?", False, 512, "left"),
        ("Compare the left and right sidebars.", False, 3456, "both"),
        ("Compare the canvas to the one in the right sidebar.", False, 3456, "both"),
        ("What is in the right sidebar?", True, 3456, "both"),
        ("What is in the sidebar?", False, 3456, "both"),
    ],
)
def test_sidebar_scope_preserves_pixels(monkeypatch, question, screen, width, edge):
    frame = Image.new("RGB", (3456, 1408))
    frame.putpixel((0, 0), (1, 2, 3))
    frame.putpixel((3455, 1407), (4, 5, 6))
    reader = Mock(return_value="Visible.")
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.describe(frame, question, screen=screen) == "Visible."
    reader.assert_called_once()
    image = reader.call_args.args[0]
    assert image.size == (width, 1408)
    if edge != "right":
        assert image.getpixel((0, 0)) == (1, 2, 3)
    if edge != "left":
        assert image.getpixel((width - 1, 1407)) == (4, 5, 6)


@pytest.mark.parametrize("width,span", [(310, 310), (900, 416), (1446, 482)])
def test_sidebar_view_keeps_heading_in_narrow_windows(width, span):
    assert icons.sidebar_view(Image.new("RGB", (width, 850)), "right").size == (
        span,
        850,
    )


@pytest.mark.parametrize("change", ["none", "focus", "owner"])
def test_icon_observer_uses_fresh_same_window_pixels(monkeypatch, change):
    from gaia.computer.providers.windows import controls

    provider = Mock()
    icon = controls.Identity(name="right sidebar blue wrench", visual=True)
    provider._entry.return_value = (42, 3, 1, icon)
    provider.win.foreground.return_value = 42
    frame = Image.new("RGB", (900, 600))
    provider._capture_window.return_value = (frame, (110, 20), Mock())
    monkeypatch.setattr(controls.time, "sleep", Mock())

    def describe(image, question):
        assert image.size == (416, 600)
        assert "wrench" not in question
        if change == "owner":
            provider._window_guard.return_value.side_effect = ComputerError("changed")
        return "Add Modifier"

    monkeypatch.setattr(icons, "describe", describe)
    observe = controls.ControlProvider.icon_observer(provider, "address")
    provider._capture_window.assert_not_called()
    if change == "focus":
        provider.win.foreground.return_value = 24
    if change == "none":
        assert observe() == "Add Modifier"
    else:
        with pytest.raises(ComputerError, match="changed"):
            observe()
    assert provider._capture_window.call_count == int(change != "focus")
    provider._entry.assert_called_once_with("address")


def _inset_panel(size=26, *, duplicate=False, second=False):
    image = Image.new("RGB", (900, 750), "#434343")
    pen = ImageDraw.Draw(image)
    for x in ([675, 800] if second else [675]):
        pen.rectangle((x, 120, x + size, 700), "#1d1d1d")
        for i in range(8):
            y = 150 + i * (size + 2)
            cx, radius = x + size // 2, size // 4
            if i == 5 or (duplicate and i == 1):
                pen.ellipse(
                    (cx - radius, y - radius, cx + radius, y + radius), fill="#a7575f"
                )
            else:
                pen.rectangle(
                    (cx - radius, y - radius, cx + radius, y + radius),
                    fill=(116, 159 + i, 255),
                )
    return image


@pytest.mark.parametrize("left", [False, True])
def test_panel_tab_uses_only_gallery_and_blind_crop(monkeypatch, left):
    frame = _inset_panel()
    if left:
        frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    reader = Mock(side_effect=["red gear", "F", "red gear icon"])
    monkeypatch.setattr(icons, "_read_image", reader)
    rect = icons.panel_tab(frame, (-1380, -100), "editor", "effect")
    x, y, right, bottom = rect
    assert abs((x + right) // 2 + 1380 - (211 if left else 688)) <= 1
    assert (y + bottom) // 2 == 190
    gallery, locate, check = reader.call_args_list
    assert gallery.args[0].size == locate.args[0].size == (400, 208)
    assert "Effects" in gallery.args[1]
    assert check.args[0].size == (96, 96)
    assert "gear" not in check.args[1]


@pytest.mark.parametrize(
    "answers",
    [
        ["none"],
        ["red delete"],
        ["red gear", "X"],
        ["red gear", "F", "red cross"],
        ["blue gear", "F", "blue gear"],
    ],
)
def test_panel_tab_requires_agreement(monkeypatch, answers):
    reader = Mock(side_effect=answers)
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.panel_tab(_inset_panel(), (0, 0), "editor", "filter") is None


def test_panel_tab_refuses_two_strips_or_unbound_request(monkeypatch):
    reader = Mock()
    monkeypatch.setattr(icons, "_read_image", reader)
    frame = _inset_panel()
    assert icons.panel_tab(frame, (0, 0), "editor", "delete") is None
    frame.paste(frame.crop((600, 0, 900, 750)), (0, 0))
    assert icons.panel_tab(frame, (0, 0), "editor", "modifier") is None
    reader.assert_not_called()


@pytest.mark.parametrize("size", [20, 26, 32, 34, 40, 52])
def test_grid_maps_one_verified_tile_to_physical_screen(monkeypatch, size):
    frame = _inset_panel(size)
    reader = Mock(side_effect=["F", "pink globe icon"])
    monkeypatch.setattr(icons, "_read_image", reader)
    target = icons.locate(frame, (-1380, -100), "right sidebar red globe")
    assert target is not None
    left, top, right, bottom = target
    assert (left + right) // 2 == 675 + size // 2 - 1380
    assert (top + bottom) // 2 == 150 + 5 * (size + 2) - 100
    first, second = reader.call_args_list
    assert first.args[0].size == (400, 208)
    expected = 96 if size <= 32 else 224
    assert second.args[0].size == (expected, expected)
    assert (right - left, bottom - top) == (size, size)
    assert "globe" not in second.args[1]


@pytest.mark.parametrize(
    "answer,check",
    [
        ("X", None),
        ("S", None),
        ("A or F", None),
        ("F", "white box"),
        ("F", "not a globe"),
        ("F", "globe or circle"),
        ("B", "red globe"),
    ],
)
def test_grid_rejects_missing_ambiguous_and_conflicting_answers(
    monkeypatch, answer, check
):
    reader = Mock(side_effect=[answer, check])
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(_inset_panel(), (0, 0), "right sidebar red globe") is None
    assert reader.call_count == (1 if check is None else 2)


@pytest.mark.parametrize("right", [False, True])
def test_wide_gutter_uses_disjoint_icons_at_their_actual_centres(monkeypatch, right):
    frame = Image.new("RGB", (900, 600), "#444444")
    pen = ImageDraw.Draw(frame)
    x = 830 if right else 20
    pen.rectangle((x, 60, x + 46, 530), fill="#191919")
    cx = x + (28 if right else 18)
    for i in range(8):
        y = 100 + i * 35
        if i == 3:
            pen.ellipse((cx - 10, y - 10, cx + 9, y + 9), fill="#1e8bcd")
        else:
            pen.rectangle((cx - 10, y - 10, cx + 9, y + 9), fill="white")
    boxes = icons._tab_buttons(frame)
    assert len(boxes) == 8
    assert all(a[3] < b[1] for a, b in zip(boxes, boxes[1:]))
    reader = Mock(side_effect=["D", "blue compass in circle"])
    monkeypatch.setattr(icons, "_read_image", reader)
    side = "right" if right else "left"
    rect = icons.locate(frame, (-900, 40), f"{side} sidebar blue compass")
    assert rect == (cx - 915, 230, cx - 885, 260)
    assert reader.call_args.args[0].size == (96, 96)
    before = icons.fingerprint(frame, (-900, 40), rect)
    pen.rectangle((cx - 17, 188, cx + 15, 222), outline="gray")
    assert icons.fingerprint(frame, (-900, 40), rect) == before


@pytest.mark.parametrize("case", ["selected", "broken", "crowded"])
def test_gutter_only_discounts_a_closed_selection_frame(case):
    frame = Image.new("RGB", (500, 500), "#444444")
    pen = ImageDraw.Draw(frame)
    pen.rectangle((400, 60, 446, 440), fill="#191919")
    for i in range(8):
        y = 100 + i * 35
        if i == 2:
            pen.rectangle((407, y - 17, 439, y + 17), fill="#262626", outline="gray")
            if case == "broken":
                pen.point((423, y - 17), fill="#262626")
            if case == "crowded":
                pen.point((410, y), fill="white")
        pen.ellipse((413, y - 10, 432, y + 9), fill="white")
    boxes = icons._tab_buttons(frame)
    if case == "selected":
        assert len(boxes) == 8
        assert boxes[2] == (408, 155, 438, 185)
    else:
        assert boxes is None


@pytest.mark.parametrize("color", ["cyan", "purple", "red"])
def test_blue_tab_requires_blue_pixels(color):
    assert not icons._tab_color(Image.new("RGB", (32, 32), color), "blue")


@pytest.mark.parametrize("case", ["uneven", "clipped"])
def test_wide_gutter_rejects_unreliable_spacing_and_cut_off_icons(case):
    frame = Image.new("RGB", (500, 500), "#444444")
    pen = ImageDraw.Draw(frame)
    pen.rectangle((400, 60, 446, 440), fill="#191919")
    for i in range(8):
        y = 100 + i * 35 + (9 if case == "uneven" and i == 3 else 0)
        radius = 17 if case == "clipped" and i == 3 else 10
        pen.rectangle((423 - radius, y - 10, 422 + radius, y + 9), fill="white")
    assert icons._tab_buttons(frame) is None


def test_grid_never_picks_between_duplicate_symbols_or_panels(monkeypatch):
    reader = Mock(return_value="F")
    monkeypatch.setattr(icons, "_read_image", reader)
    with pytest.raises(ComputerError, match="Repeated icon"):
        icons.locate(_inset_panel(duplicate=True), (0, 0), "right sidebar globe")
    assert icons._tab_buttons(_inset_panel(second=True)) is None


@pytest.mark.parametrize(
    "case",
    [
        "moved",
        "hover",
        "wrong",
        "ambiguous",
        "shift",
        "repaint",
        "empty",
        "other",
        "isolated",
        "left",
    ],
)
def test_inset_sidebar_requires_reciprocal_highlight(case):
    origin = (-1024, 40)
    rect = (-592, 232, -576, 248)

    def capture(active, dx=0, redraw=False):
        frame = Image.new("RGB", (610, 380), "#202020")
        pen = ImageDraw.Draw(frame)
        if case != "isolated":
            edge = 426 if case == "left" else 454
            pen.line((edge, 0, edge, frame.height - 1), "#343434")
        for row in range(6):
            x = 440 + dx
            y = 72 + row * 32
            if row in active:
                pen.rectangle((x - 13, y - 13, x + 13, y + 13), "#343434")
            if case != "empty":
                if redraw:
                    pen.rectangle((x - 8, y - 8, x + 8, y + 8), "orange")
                else:
                    color = "#80bcff" if row in active else "#598ad0"
                    pen.line((x - 6, y - 6, x + 6, y + 6), color, width=4)
        return icons.tab_strip(frame, origin, rect)

    before = capture([1, 2] if case == "ambiguous" else [1])
    after = capture(
        {"hover": [1, 4], "wrong": [3]}.get(case, [4]),
        dx=7 if case == "shift" else 0,
        redraw=case == "repaint",
    )
    if case == "other":
        after = capture([4], dx=22)
    assert bool(icons.tab_highlight_moved(before, after)) == (case in ("moved", "left"))
    if case in ("moved", "left"):
        # Reversing the same transition clears the target. The inactive
        # strip on its outer edge must not be mistaken for the panel.
        assert icons.tab_highlight_moved(after, before) is None


@pytest.mark.parametrize("case", ["selected", "interrupted", "moved", "changed"])
@pytest.mark.parametrize("name", ["right sidebar square", "panel for effect"])
def test_sidebar_hover_precedes_single_verified_press(monkeypatch, case, name):
    from gaia.computer.providers.windows import controls

    def frame(active, hover=False):
        image = Image.new("RGB", (600, 400), "#1d1d1d")
        pen = ImageDraw.Draw(image)
        pen.rectangle((453, 0, 599, 399), "#303030")
        for y in (100, 128):
            fill = "#303030" if active == y else "#232323" if hover else "#1d1d1d"
            pen.rectangle((427, y - 13, 452, y + 12), fill)
            pen.rectangle((434, y - 6, 446, y + 6), outline="#99bbff", width=2)
        return image

    initial, preview, final = frame(100), frame(100, True), frame(128)
    rect = (432, 120, 448, 136)
    if case == "changed":
        ImageDraw.Draw(preview).rectangle(rect, fill="white")
    ident = controls.Identity(
        name=name,
        rect=rect,
        visual_frame=(0, 0, *initial.size),
        icon_pixels=icons.fingerprint(initial, (0, 0), rect),
    )
    owner = Mock(expected_visual_label=None)
    owner._table.owner.return_value = (1, "window")
    owner.win.pid.return_value = owner.win.foreground.return_value = 1
    owner.win.class_name.return_value = "window"
    owner.win.hover_button.return_value = 10
    owner._com.side_effect = [[], (ident, None), (ident, None), [], []]
    if case == "interrupted":
        owner.input_guard.check_since.side_effect = controls.UserInterrupted("Stop")
    shots = [
        (initial, (0, 0)),
        (preview, (20, 0) if case == "moved" else (0, 0)),
        (final, (0, 0)),
        (final, (0, 0)),
    ]
    monkeypatch.setattr(controls.time, "sleep", Mock())
    monkeypatch.setattr(visual, "capture", Mock(side_effect=shots))
    args = (owner, 1, 1, 1, ident, None, (9, Mock()))
    if case == "selected":
        assert controls.ControlProvider._visual_click(*args)["now"] == "selected"
        owner.win.click.assert_called_once()
        assert visual.capture.call_count == 4
    else:
        with pytest.raises((controls.UserInterrupted, ComputerError)):
            controls.ControlProvider._visual_click(*args)
        owner.win.click.assert_not_called()
    owner.win.hover_button.assert_called_once()


@pytest.mark.parametrize(
    "case",
    ["aligned", "duplicate", "other row", "too far", "shifted", "missing", "extra"],
)
def test_split_heading_requires_agreement_at_both_scales(monkeypatch, case):
    def box(x, y=80, height=40):
        return SimpleNamespace(x=x, y=y, width=height, height=height)

    left = [("Pick", box(200)), ("a", box(250))]
    right = [
        (
            "color",
            box(350 if case == "too far" else 300, 130 if case == "other row" else 80),
        )
    ]
    lines = [right, left]
    if case == "duplicate":
        lines.append(left)
    offset = 80 if case == "shifted" else 0
    retry = [
        (w, box(offset + i, 64, 32))
        for i, w in zip((160, 200, 240), ("Pick", "a", "color"))
    ]
    if case == "extra":
        retry.append(("now", box(280, 64, 32)))
    read = Mock(
        side_effect=[
            (lines, (2000, 1000)),
            ([] if case == "missing" else [retry], (1600, 800)),
        ]
    )
    monkeypatch.setattr(visual, "_lines", read)
    hit = visual.read(
        Image.new("RGB", (3000, 1500)), (-500, 20), "Pick a color", whole_line=True
    )
    if case == "aligned":
        assert hit.standalone and hit.rect == (-200, 140, 10, 200)
        assert read.call_args.args[0].size == (800, 400)
    else:
        assert hit is None
    if case in ("duplicate", "other row", "too far"):
        read.assert_called_once()


def test_reduced_heading_preserves_coordinates_and_only_ignores_a_bullet(monkeypatch):
    def word(text, x):
        return text, SimpleNamespace(x=x, y=100, width=40, height=40)

    line = [word("•", 50), word("Quarterly", 100), word("review", 150)]
    monkeypatch.setattr(visual, "_lines", lambda image: ([line], (1600, 800)))
    args = Image.new("RGB", (3200, 1600)), (-400, 20), "Quarterly review"
    assert visual.read_heading(*args) is None
    assert visual.read_heading(*args, bullet=True).rect == (-200, 220, -20, 300)
    line[0] = word("Other", 50)
    assert visual.read_heading(*args, bullet=True) is None
    line.pop(0)
    assert visual.read_heading(*args).rect == (-200, 220, -20, 300)


@pytest.mark.parametrize("heading", ["Team", "Owner", "Agent"])
def test_who_ranking_requires_matching_metric(monkeypatch, heading):
    def word(text, x, y):
        return text, SimpleNamespace(x=x, y=y, width=30, height=12)

    lines = [
        [word(heading, 20, 10), word("Cases", 100, 10)],
        [word("North", 20, 30), word("22", 100, 30)],
        [word("South", 20, 50), word("18", 100, 50)],
    ]
    monkeypatch.setattr(visual, "_lines", lambda image: (lines, (160, 90)))
    compare = icons._compare_visible_rows
    assert compare(None, "Who has the most cases?", order_only=True) == (
        (heading, "Cases"),
        ("North", "South"),
    )
    with pytest.raises(ComputerError, match="verify every row"):
        compare(None, "Who has the fewest returns?", order_only=True)


def _sidebar_fixture(selected, x=13):
    image = Image.new("RGB", (720, 410), "white")
    draw = ImageDraw.Draw(image)
    for row in range(8):
        y = 30 + row * 38
        color = "royalblue" if row in selected else "gray"
        draw.rectangle((x, y, x + 31, y + 31), fill=color)
        draw.line((x + 7, y + 6, x + 16 + row, y + 24), fill="black", width=2)
    return image


@pytest.mark.parametrize("right", [False, True])
def test_sidebar_selection_requires_transfer_and_same_geometry(right):
    x = 675 if right else 13
    name = "right sidebar move" if right else "left sidebar move"

    def read(active, offset=0):
        rect = (x - 800, 116, x - 768, 148)
        return icons.sidebar_column(
            _sidebar_fixture(active, x + offset), (-800, 10), rect, name
        )

    before = read([0])
    assert icons.selection_moved(before, read([2]))
    assert not icons.selection_moved(before, read([2], 6))
    for state in ([], [0], [0, 2], [3]):
        assert not icons.selection_moved(before, read(state))


@pytest.mark.parametrize("reply", ["Move", "Transform", "UNKNOWN"])
def test_sidebar_grounds_one_button_and_checks_its_name(monkeypatch, reply):
    reader = Mock(side_effect=["3", reply])
    monkeypatch.setattr(icons, "_read_image", reader)
    args = _sidebar_fixture([0]), (-800, 10), "left sidebar move"
    if reply == "Move":
        assert icons.locate(*args) == (-787, 116, -755, 148)
    else:
        with pytest.raises(icons.NeedsTooltip, match="No distinct icon") as exc:
            icons.locate(*args)
        assert exc.value.rect == (-787, 116, -755, 148)
    assert reader.call_count == 2
    assert "move" not in reader.call_args.args[1].lower()


@pytest.mark.parametrize("index", ["0", "9", "3 or 4", "03", "-1", None])
def test_sidebar_rejects_missing_or_ambiguous_rows(monkeypatch, index):
    reader = Mock(return_value=index)
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(_sidebar_fixture([0]), (0, 0), "left sidebar move") is None
    reader.assert_called_once()


@pytest.mark.parametrize("right", [False, True])
def test_sidebar_phrase_requires_exact_tooltip_and_single_model_read(
    monkeypatch, right
):
    reader = Mock(return_value="3")
    monkeypatch.setattr(icons, "_read_image", reader)
    x = 675 if right else 13
    name = "right sidebar select box" if right else "left sidebar select box"
    image = _sidebar_fixture([0], x)
    origin = (-800, 10)
    with pytest.raises(icons.NeedsTooltip) as proposed:
        icons.locate(image, origin, name)
    reader.assert_called_once()
    rect = proposed.value.rect
    assert rect == (x - 800, 116, x - 768, 148)
    # A short popup occludes part of an unrelated caption in the original.
    start = x - 90 if right else x + 38
    ImageDraw.Draw(image).text((start, 106), "Unrelated background text", fill="black")
    after = image.copy()
    ImageDraw.Draw(after).rectangle((start, 100, start + 79, 127), fill="black")
    ocr = Mock(return_value=([line("Select", 8, 3) + line("Box", 34, 3)], (80, 28)))
    monkeypatch.setattr(visual, "_lines", ocr)

    def read(label):
        return icons.tooltip_heading(after, origin, rect, label, baseline=image)

    assert read(name)
    assert ocr.call_args.args[0].size == (80, 28)
    for label in ("select", "box", "box select", "select all"):
        assert read(name.replace("select box", label)) is None
    ocr.return_value = ([line("Select", 8, 3) + line("Box", 55, 3)], (80, 28))
    assert read(name) is None
    ocr.reset_mock()
    assert icons.tooltip_heading(after, origin, rect, name, baseline=after) is None
    ocr.assert_not_called()


def test_verified_toggle_tolerates_only_sparse_one_level_rounding():
    baseline = bytes([120] * 576)
    assert icons.toggle_pixels_match(baseline, bytes([121, 119, 121]) + baseline[3:])
    assert not icons.toggle_pixels_match(baseline, bytes([122]) + baseline[1:])
    assert not icons.toggle_pixels_match(baseline, bytes([119] * 25) + baseline[25:])
    assert not icons.toggle_pixels_match(baseline, baseline[1:])


def test_palette_discovers_either_edge_and_refuses_two_columns():
    image = _sidebar_fixture([1])
    assert icons.palette_region(image) == "left sidebar "
    right = _sidebar_fixture([2], 675)
    assert icons.palette_region(right) == "right sidebar "
    assert icons.palette_region(_sidebar_fixture([])) is None
    assert icons.palette_region(image.crop((0, 0, 100, 410))) is None
    image.paste(right.crop((600, 0, 720, 410)), (600, 0))
    with pytest.raises(ComputerError, match="Too many similar"):
        icons.palette_region(image)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("approved", [True, False])
def test_palette_binds_inferred_side_to_approved_tool(monkeypatch, side, approved):
    from gaia.computer.providers.windows import controls

    info = SimpleNamespace(hwnd=10, class_name="Editor")
    provider = Mock()
    provider.toolbar_request = "tool palette move" if approved else "tool palette zoom"
    provider.win.foreground.return_value = 10
    image = _sidebar_fixture([1], 13 if side == "left" else 675)
    provider._capture_window.return_value = (image, (-800, 10), Mock())
    reader = Mock(side_effect=["3", "Move"])
    monkeypatch.setattr(icons, "_read_image", reader)
    found = controls.ControlProvider._visual_match(
        provider, info, "tool palette move", icon=True
    )
    if approved:
        assert found.name == side + " sidebar move"
        assert found.centre()[0] == (-771 if side == "left" else -109)
        assert reader.call_count == 2
    else:
        assert found is None
        reader.assert_not_called()
        provider.focus_window.assert_not_called()


@pytest.mark.parametrize("auto", [True, False])
def test_palette_select_is_idempotent_but_explicit_click_stays_actionable(
    monkeypatch, auto
):
    from gaia.computer.providers.windows import controls

    query = "tool palette move" if auto else "left sidebar move"
    provider = Mock()
    provider.toolbar_request = query
    provider.win.foreground.return_value = 10
    info = SimpleNamespace(hwnd=10, class_name="Editor")
    provider._capture_window.return_value = (_sidebar_fixture([2]), (0, 0), Mock())
    monkeypatch.setattr(icons, "_read_image", Mock(side_effect=["3", "Move"]))
    found = controls.ControlProvider._visual_match(provider, info, query, icon=True)
    assert found.visual_selected is auto
    assert found.actions == ([] if auto else ["click"])


@pytest.mark.parametrize("case", ["active", "denied", "lost", "takeover"])
def test_background_palette_rechecks_after_activation(monkeypatch, case):
    from gaia.computer.errors import Refused
    from gaia.computer.providers.windows import controls

    provider = Mock()
    query = provider.toolbar_request = "tool palette move"
    info = SimpleNamespace(hwnd=10, class_name="Editor")
    provider.win.foreground.side_effect = [11, 12 if case == "lost" else 10]
    provider.focus_window.return_value = case != "denied"
    if case == "takeover":
        provider.input_guard.watch.return_value.side_effect = Refused("Interrupted")
    before = (_sidebar_fixture([1]), (0, 0), Mock())
    after = (_sidebar_fixture([2]), (0, 0), Mock())
    provider._capture_window.side_effect = [before, after, after]
    reader = Mock(side_effect=["3", "Move"])
    monkeypatch.setattr(icons, "_read_image", reader)
    match = controls.ControlProvider._visual_match
    if case == "active":
        result = match(provider, info, query, icon=True)
        assert result.visual_selected and not result.actions
        assert provider._capture_window.call_count == 3
    else:
        with pytest.raises(
            Refused,
            match={"denied": "front", "lost": "lost focus", "takeover": "Interrupted"}[
                case
            ],
        ):
            match(provider, info, query, icon=True)
        if case != "lost":
            reader.assert_not_called()
    provider.focus_window.assert_called_once_with(
        10, provider.input_guard.watch.return_value, activation_only=True
    )
    provider.win.click.assert_not_called()


def test_sidebar_keeps_short_final_face_when_active_row_changes():
    receipts = []
    for selected in (1, 2):
        image = _sidebar_fixture([selected])
        draw = ImageDraw.Draw(image)
        draw.rectangle((13, 30 + 7 * 38, 44, 34 + 7 * 38), fill="white")
        if selected == 1:
            draw.rectangle((13, 68, 44, 69), fill="white")
        receipts.append(
            icons.sidebar_column(image, (0, 0), (13, 106, 45, 138), "left sidebar move")
        )
    assert all(len(r[0]) == 8 for r in receipts)
    assert icons.selection_moved(*receipts)


def test_sidebar_neutral_hover_is_not_a_selection():
    image = _sidebar_fixture([1])
    ImageDraw.Draw(image).rectangle((13, 106, 44, 137), fill=(136, 136, 136))
    assert icons._column(image)[1] == 1
    ImageDraw.Draw(image).rectangle((13, 106, 44, 137), fill="red")
    assert icons._column(image) is None


@pytest.mark.parametrize("right", [False, True])
def test_hover_requires_adjacent_heading(monkeypatch, right):
    rect = (-125, 116, -93, 148) if right else (-787, 116, -755, 148)
    name = "right sidebar move" if right else "left sidebar move"
    args = _sidebar_fixture([0]), (-800, 10), rect, name
    reader = Mock()
    monkeypatch.setattr(visual, "_lines", reader)
    x = 300 if right else 20
    heading = line("Move", x=x)
    reader.return_value = ([heading], (340, 74))
    assert icons.tooltip_heading(*args) == (x, 20)
    for rows in (
        [],
        [line("Other", y=3), heading],
        [line("Move", x=140)],
        [heading + line("all")],
    ):
        reader.return_value = (rows, (340, 74))
        assert icons.tooltip_heading(*args) is None


@pytest.mark.parametrize("right", [False, True])
def test_overlapping_tooltips_retry_only_blank_crop_and_restore_offsets(
    monkeypatch, right
):
    baseline = Image.new("RGB", (580, 200), "gray")
    current = baseline.copy()
    x = 410 if right else 100
    ImageDraw.Draw(current).rectangle((x, 80, x + 99, 109), fill="black")
    rect = (520, 80, 552, 112) if right else (58, 80, 90, 112)
    name = "right sidebar scale" if right else "left sidebar scale"
    args = current, (0, 0), rect, name
    heading = line("Scale", x=82 if right else 22, y=18)
    reader = Mock(side_effect=[([], (100, 30)), ([heading], (124, 54))])
    monkeypatch.setattr(visual, "_lines", reader)
    assert icons.tooltip_heading(*args, baseline=baseline) == (300 if right else 20, 22)
    assert [c.args[0].size for c in reader.call_args_list] == [(100, 30), (124, 54)]
    reader.reset_mock()
    reader.side_effect = [([line("Rotate")], (100, 30))]
    assert icons.tooltip_heading(*args, baseline=baseline) is None
    reader.assert_called_once()
    assert icons.tooltip_heading(*args, baseline=current) is None
    reader.assert_called_once()


@pytest.mark.parametrize(
    "case", ["stable", "late", "moving", "lost", "interrupt", "shift"]
)
def test_hover_confirmation(monkeypatch, case):
    from gaia.computer.providers.windows import controls

    owner = Mock()
    owner.win.foreground.return_value = 0 if case == "lost" else 10
    image = _sidebar_fixture([0])
    origin = (1, 0) if case == "shift" else (0, 0)
    target = SimpleNamespace(
        visual_frame=(0, 0, *image.size), rect=(), name="left sidebar move"
    )
    monkeypatch.setattr(controls.time, "sleep", Mock())
    monkeypatch.setattr(visual, "capture", Mock(return_value=(image, origin)))
    heading = Mock(
        side_effect=[None, (1, 2), (2, 2), (2, 3) if case == "moving" else (2, 2)]
    )
    if case == "late":
        heading.side_effect = [None, None, (2, 2), (2, 2)]
    monkeypatch.setattr(icons, "tooltip_heading", heading)
    if case == "interrupt":
        owner.input_guard.check_since.side_effect = controls.Refused("Interrupted")
    if case in ("stable", "late", "moving"):
        verified = controls.ControlProvider._verify_tooltip(owner, 10, target, 3)
        assert verified is (case != "moving")
        assert heading.call_count == 4
    else:
        with pytest.raises(controls.Refused):
            controls.ControlProvider._verify_tooltip(owner, 10, target, 3)
        heading.assert_not_called()


@pytest.mark.parametrize(
    "case", ["found", "missing", "old", "shift", "interrupt", "owner"]
)
def test_nearby_sidebar_only_previews_unselected_peers(monkeypatch, case):
    from gaia.computer.providers.windows import controls

    frame = _sidebar_fixture([4])
    origin = (-800, 10)
    rect = (-787, 154, -755, 186)
    ident = controls.Identity(
        rect=rect, name="left sidebar move", visual_frame=(*origin, *frame.size)
    )
    sidebar = icons.sidebar_column(frame, origin, rect, ident.name)
    assert sidebar[-1] == 3
    owner = Mock()
    owner._table.owner.return_value = (1, "window")
    owner.win.pid.return_value = 2 if case == "owner" else 1
    owner.win.class_name.return_value = "window"
    owner.win.hover_button.side_effect = range(11, 18)
    owner._verify_tooltip.side_effect = (
        [False, True] if case == "found" else [False] * 6
    )
    if case == "interrupt":
        owner.input_guard.check_since.side_effect = [
            None,
            controls.Refused("Interrupted"),
        ]
    monkeypatch.setattr(controls, "_wait_for_preview", Mock())
    monkeypatch.setattr(
        visual,
        "capture",
        Mock(return_value=(frame, (0, 0) if case == "shift" else origin)),
    )
    monkeypatch.setattr(
        icons, "tooltip_heading", Mock(return_value=(4, 5) if case == "old" else None)
    )
    args = owner, 10, ident, 9, frame, origin, sidebar
    if case == "found":
        candidate, before, point, marker = controls.ControlProvider._nearby_tooltip(
            *args
        )
        assert before[-1] == 6
        assert candidate.rect == (-787, 268, -755, 300)
        assert point == candidate.centre()
        assert marker == 12
        assert owner.win.hover_button.call_count == 2
    else:
        with pytest.raises(controls.Refused):
            controls.ControlProvider._nearby_tooltip(*args)
        assert owner.win.hover_button.call_count == (5 if case == "missing" else 0)
    owner.win.click.assert_not_called()


@pytest.mark.parametrize(
    "case", ["move", "twice", "resize", "input", "owner", "focus", "changed", "stale"]
)
def test_tooltip_translation_before_press(monkeypatch, case):
    from gaia.computer.providers.windows import controls

    frame = _sidebar_fixture([4])
    rect = (13, 144, 45, 176)
    ident = controls.Identity(
        name="left sidebar move",
        rect=rect,
        visual_frame=(0, 0, *frame.size),
        icon_pixels=icons.fingerprint(frame, (0, 0), rect),
        needs_tooltip=True,
    )
    offset = (-810, -38)
    moved = ident.in_visual_frame((*offset, *frame.size))
    owner = Mock()
    owner._table.owner.return_value = (1, "window")
    owner.win.pid.side_effect = [1, 2] if case == "owner" else lambda _: 1
    owner.win.class_name.return_value = "window"
    owner.win.foreground.side_effect = [1, 2] if case == "focus" else lambda: 1
    owner.win.window_frame.return_value = moved.visual_frame
    owner._com.side_effect = [
        [],
        (ident, None),
        (ident, None),
        (moved, None),
        (moved, None),
    ]
    owner.win.hover_button.side_effect = [10, 11]
    owner._verify_tooltip.side_effect = (
        lambda *a, **kw: controls.ControlProvider._verify_tooltip(owner, *a, **kw)
    )
    if case == "input":
        owner.input_guard.check_since.side_effect = [
            None,
            controls.UserInterrupted("Stop"),
        ]
    fresh = _sidebar_fixture([5]) if case == "changed" else frame
    shots = [
        (frame, (0, 0)),
        (frame.resize((710, 410)) if case == "resize" else frame, offset),
        (fresh, offset),
        (fresh, (4, 6) if case == "twice" else offset),
        (fresh, offset),
        (fresh, offset),
    ]
    monkeypatch.setattr(controls.time, "sleep", Mock())
    monkeypatch.setattr(visual, "capture", Mock(side_effect=shots))
    heading = (3, 5)
    monkeypatch.setattr(
        icons,
        "tooltip_heading",
        Mock(
            side_effect=[
                None,
                heading if case == "stale" else None,
                heading,
                heading,
                heading,
            ]
        ),
    )
    owner.win.click.side_effect = RuntimeError("press boundary")
    error = (
        RuntimeError
        if case == "move"
        else controls.UserInterrupted if case == "input" else controls.Refused
    )
    with pytest.raises(error):
        controls.ControlProvider._visual_click(owner, 1, 1, 1, ident, None, (9, Mock()))
    if case == "move":
        owner.win.click.assert_called_once_with(
            *moved.centre(),
            1,
            on_sent=owner._pointer.pulse,
            visual_frame=moved.visual_frame,
        )
        assert owner._pointer.show.call_count == 2
        assert owner.win.hover_button.call_count == 2
    else:
        owner.win.click.assert_not_called()


@pytest.mark.parametrize("case", ["active", "neighbor", "changed", "lost", "mismatch"])
def test_palette_confirms_active_tool_without_a_press(monkeypatch, case):
    from gaia.computer.providers.windows import controls

    image = _sidebar_fixture([4])
    y = 144 if case == "neighbor" else 182
    rect = (13, y, 45, y + 32)
    ident = controls.Identity(
        name="left sidebar scale",
        icon_pixels=icons.fingerprint(image, (0, 0), rect),
        rect=rect,
        needs_tooltip=True,
        palette_selection=True,
        visual_frame=(0, 0, *image.size),
    )
    owner = Mock()
    owner._com.return_value = []
    owner._table.owner.return_value = (1, "window")
    owner.win.pid.return_value = 1
    owner.win.class_name.return_value = "window"
    owner.win.foreground.return_value = 2 if case == "lost" else 1
    owner.win.hover_button.side_effect = [10, 11]
    owner._verify_tooltip.side_effect = [False, True] if case == "neighbor" else [True]
    owner._nearby_tooltip.side_effect = (
        lambda *a: controls.ControlProvider._nearby_tooltip(owner, *a)
    )
    monkeypatch.setattr(controls, "_preview_click", Mock(return_value=ident.centre()))
    monkeypatch.setattr(controls, "_wait_for_preview", Mock())
    shots = [(image, (0, 0))] * (2 if case == "neighbor" else 1)
    shots.append((_sidebar_fixture([5]) if case == "changed" else image, (0, 0)))
    monkeypatch.setattr(visual, "capture", Mock(side_effect=shots))
    headings = [None] * (3 if case == "neighbor" else 1)
    headings.append(None if case == "mismatch" else (2, 5))
    monkeypatch.setattr(icons, "tooltip_heading", Mock(side_effect=headings))
    args = owner, 1, 1, 1, ident, None, (9, Mock())
    if case in ("active", "neighbor"):
        receipt = controls.ControlProvider._visual_click(*args)
        assert receipt["action"] == "controls" and receipt["already_selected"]
        assert receipt["confirmed"] and receipt["now"] == "selected"
    else:
        with pytest.raises(controls.Refused):
            controls.ControlProvider._visual_click(*args)
    owner.win.click.assert_not_called()


@pytest.mark.parametrize("stale", [True, False])
def test_uncertain_active_icon_is_never_pressed(monkeypatch, stale):
    from gaia.computer.providers.windows import controls

    image = _sidebar_fixture([3])
    rect = (13, 144, 45, 176)
    ident = controls.Identity(
        name="left sidebar transform",
        icon_pixels=icons.fingerprint(image, (0, 0), rect),
        rect=rect,
        needs_tooltip=True,
        visual_frame=(0, 0, *image.size),
    )
    owner = Mock()
    owner._com.return_value = []
    owner._table.owner.return_value = (1, "window")
    owner.win.pid.return_value = 1
    owner.win.class_name.return_value = "window"
    owner._nearby_tooltip.side_effect = controls.Refused("No neighbor")
    monkeypatch.setattr(controls, "_preview_click", Mock(return_value=ident.centre()))
    monkeypatch.setattr(visual, "capture", Mock(return_value=(image, (0, 0))))
    monkeypatch.setattr(
        icons, "tooltip_heading", Mock(return_value=(5, 5) if stale else None)
    )
    with pytest.raises(
        controls.Refused, match="No distinct" if stale else "No neighbor"
    ):
        controls.ControlProvider._visual_click(owner, 1, 1, 1, ident, None, (9, Mock()))
    assert owner._nearby_tooltip.call_count == int(not stale)
    owner.win.hover_button.assert_not_called()
    owner.win.click.assert_not_called()


def line(text, x=40, y=20):
    return [(text, SimpleNamespace(x=x, y=y, width=20, height=12))]


def frame(count=1):
    image = Image.new("RGB", (280, 300), "white")
    draw = ImageDraw.Draw(image)
    for i in range(count):
        draw.rectangle((82, 70 + i * 28, 110, 77 + i * 28), fill="#999999")
    return image


@pytest.mark.parametrize("faint", ["Undo", "Urdo", "Redo"])
def test_faint_text_can_only_veto_a_click(monkeypatch, faint):
    image = frame()
    reader = Mock(
        side_effect=[
            ([line("Undo")], image.size),
            ([], image.size),
            ([line(faint)], image.size),
        ]
    )
    monkeypatch.setattr(visual, "_lines", reader)
    if faint == "Redo":
        assert visual.read(image, (-300, 50), "Undo") == visual.Label(
            "Undo", (-260, 70, -240, 82), True
        )
    else:
        with pytest.raises(ComputerError, match="More than one"):
            visual.read(image, (-300, 50), "Undo")
    assert reader.call_count == 3


def test_lots_of_fine_print_has_fixed_ocr_budget(monkeypatch):
    image = frame(8)
    reader = Mock(side_effect=[([line("Save")], image.size)] + [([], image.size)] * 3)
    monkeypatch.setattr(visual, "_lines", reader)
    assert visual.read(image, (0, 0), "Save").standalone
    assert reader.call_count == 4


def test_low_contrast_retry_maps_back_to_original_window(monkeypatch):
    image = frame(0)
    reader = Mock(
        side_effect=[
            ([], image.size),
            ([line("Export")], (560, 600)),
        ]
    )
    monkeypatch.setattr(visual, "_lines", reader)
    assert visual.read(image, (-150, 80), "Export") == visual.Label(
        "Export", (-130, 90, -120, 96), True
    )
    assert reader.call_args.args[0].size == (560, 600)


def test_enhancement_never_promotes_a_substring(monkeypatch):
    image = frame(0)
    reader = Mock(return_value=([line("Save") + line("as", 65)], image.size))
    monkeypatch.setattr(visual, "_lines", reader)
    assert not visual.read(image, (0, 0), "Save").standalone
    reader.assert_called_once()


@pytest.mark.parametrize(
    "location,dimensions,expected",
    [
        ("top toolbar", (601, 100), (-760, 110, -700, 130)),
        ("bottom status bar", (601, 101), (-760, 311, -700, 331)),
        ("bottom toolbar", (601, 101), (-760, 311, -700, 331)),
        ("left sidebar", (200, 302), (-800, 150, -780, 211)),
        ("right sidebar", (201, 302), (-400, 150, -380, 211)),
    ],
)
def test_icon_region_maps_once_to_desktop(monkeypatch, location, dimensions, expected):
    image = Image.new("RGB", (601, 302), "white")
    reader = Mock(side_effect=[{"bbox_2d": [100, 200, 200, 400]}, "YES"])
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(image, (-820, 90), location + " search") == expected
    region, prompt = reader.call_args_list[0].args
    assert region.size == dimensions
    assert "search" in prompt and location not in prompt


def test_region_excludes_identical_icon_outside_but_never_expands_on_miss(monkeypatch):
    image = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(image)
    for y in (40, 240):
        draw.ellipse((46, y + 6, 74, y + 34), fill="red")
    reader = Mock(side_effect=[{"bbox_2d": [100, 400, 200, 800]}, "YES", {}])
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(image, (0, 0), "top toolbar record") == (40, 40, 80, 80)
    assert icons.locate(image, (0, 0), "top toolbar absent") is None
    assert reader.call_count == 3


def test_icon_verification_preserves_edges_and_excludes_neighbor(monkeypatch):
    image = Image.new("RGB", (400, 200), "red")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 79, 59), fill="black")
    # Thin edge details distinguish a symbol from a plain centered line.
    draw.line((40, 50, 79, 50), fill="white", width=3)
    draw.line((60, 40, 60, 59), fill="white", width=3)
    reader = Mock(side_effect=[{"bbox_2d": [100, 200, 200, 300]}, "YES"])
    monkeypatch.setattr(icons, "_read_image", reader)
    assert icons.locate(image, (40, -10), "plus") == (80, 30, 120, 50)
    patch, question = reader.call_args.args
    assert patch.size == (168, 168)
    left, top, right, bottom = patch.getbbox()
    assert (left, right, bottom - top) == (21, 147, 63)
    assert abs(top - (168 - bottom)) <= 1  # odd leftover pixel
    red, green, blue = patch.split()
    assert red.tobytes() == green.tobytes() == blue.tobytes()
    assert "plus" in question


def test_repeated_glyph_vetoes_even_a_confident_prediction(monkeypatch):
    image = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(image)
    for x, y in [(40, 40), (210, 120)]:
        draw.ellipse((x + 6, y + 6, x + 34, y + 34), fill="red")
    box = {"bbox_2d": [100, 200, 200, 400]}
    reader = Mock(side_effect=[box, box, "YES"])
    monkeypatch.setattr(icons, "_read_image", reader)
    with pytest.raises(ComputerError, match="Repeated icon"):
        icons.locate(image, (-100, 60), "Record")
    reader.assert_called_once()
    draw.rectangle((210, 120, 250, 160), fill="white")
    assert icons.locate(image, (-100, 60), "Record") == (-60, 100, -20, 140)


@pytest.mark.parametrize("second", [None, "NO", "YES or NO", "yes"])
def test_zoom_can_only_confirm_the_original_point(monkeypatch, second):
    image = Image.new("RGB", (1200, 400), "white")
    ImageDraw.Draw(image).rectangle((590, 190, 610, 210), fill="black")
    reader = Mock(side_effect=[{"bbox_2d": [485, 450, 515, 550]}, second])
    monkeypatch.setattr(icons, "_read_image", reader)
    if second == "yes":
        assert icons.locate(image, (-1200, 30), "Stop") == (-618, 210, -582, 250)
    else:
        with pytest.raises(ComputerError, match="closer view"):
            icons.locate(image, (-1200, 30), "Stop")
    assert reader.call_count == 2
    assert reader.call_args.args[0].size == (168, 168)


@pytest.mark.parametrize(
    "case", ["same", "neighbor", "absent", "malformed", "unscoped"]
)
def test_icon_zoom_never_redirects_to_a_neighbor(monkeypatch, case):
    image = Image.new("RGB", (1200, 400), "white")
    # 400x400 sidebar. Original point (100, 100) is (64, 64) in the zoom.
    original = {"bbox_2d": [225, 225, 275, 275]}
    replies = {
        "same": {"bbox_2d": [390, 400, 610, 600]},
        "neighbor": {"bbox_2d": [390, 710, 610, 900]},
        "absent": {},
        "malformed": {"bbox_2d": [1, 2]},
    }
    reader = Mock(side_effect=[original, "NO", replies.get(case)])
    monkeypatch.setattr(icons, "_read_image", reader)
    label = "menu" if case == "unscoped" else "left sidebar menu"
    with pytest.raises(ComputerError) as error:
        icons.locate(image, (-700, 80), label)
    if case == "same":
        assert isinstance(error.value, icons.PartialIcon)
        assert error.value.rect == (-610, 170, -590, 190)
    else:
        assert not isinstance(error.value, icons.PartialIcon)
    assert reader.call_count == (2 if case == "unscoped" else 3)


@pytest.mark.parametrize("duplicate", [True, False])
def test_tiny_repeated_corner_requires_a_unique_full_icon_and_a_peer(
    monkeypatch, duplicate
):
    image = Image.new("RGB", (1200, 400), "white")
    draw = ImageDraw.Draw(image)
    for x in (100, 200):
        draw.line((x - 8, 100, x + 6, 100), fill="black", width=2)
        if x == 100 or duplicate:
            draw.line((x - 7, 88, x - 7, 106), fill="black", width=2)
    reader = Mock(
        side_effect=[
            {"bbox_2d": [235, 235, 265, 265]},
            {"bbox_2d": [375, 375, 625, 625]},
        ]
    )
    monkeypatch.setattr(icons, "_read_image", reader)
    with pytest.raises(ComputerError) as failure:
        icons.locate(image, (-100, 50), "left sidebar files")
    assert reader.call_count == 2
    if duplicate:
        assert "Repeated icon" in str(failure.value)
    else:
        assert isinstance(failure.value, icons.PartialIcon)
        assert failure.value.rect == (-6, 144, 6, 156)


@pytest.mark.parametrize("variant", ["valid", "flat", "close", "shifted", "outside"])
def test_merged_workspace_strip(monkeypatch, variant):
    image = frame()
    if variant != "flat":
        ImageDraw.Draw(image).rectangle((14, 35, 46, 57), fill="gray")
    first = line("Start", 26 if variant == "close" else 20, 40)
    tab = line("Stage", 60, 40)
    lines = [
        first + tab,
        line("Next", 100, 40),
        line("End", 300 if variant == "outside" else 140, 40),
    ]
    hit = visual.match(lines, "Stage", (-30, 20), image.size, image.size)
    other = line("Stage", 64 if variant == "shifted" else 60, 40)
    monkeypatch.setattr(visual, "_lines", lambda _: ([other], image.size))
    assert visual._tab_strip(image, (-30, 20), hit, lines, image.size) == (
        variant == "valid"
    )


@pytest.mark.parametrize(
    "prefix, height, offset, valid",
    [
        ("E_:", 6, 0, True),
        ("Not", 6, 0, False),
        ("•", 12, 0, False),
        ("•", 6, 5, False),
    ],
)
def test_dropdown_status_only_confirms_with_matching_zoom(
    monkeypatch, prefix, height, offset, valid
):
    image = frame()
    arrow = line("v", 112)
    arrow[0][1].height = height
    row = (
        line(prefix, 12)
        + line("Edit", 60)
        + line("Mode", 85)
        + arrow
        + line("View", 155)
    )
    monkeypatch.setattr(visual, "_lines", lambda _: ([row], image.size))
    zoom = Mock(
        return_value=visual.Label("Edit Mode", (60 + offset, 20, 105, 32), False)
    )
    monkeypatch.setattr(visual, "read_small_label", zoom)
    args = image, (0, 0), "Edit Mode"
    assert visual.read(*args, whole_line=True) is None
    assert visual.read(*args, whole_line=True, verify=True, presence_only=True) is None
    assert not visual.read(*args).standalone
    zoom.assert_not_called()
    assert bool(visual.read(*args, whole_line=True, verify=True)) == valid


@pytest.mark.parametrize(
    "kind", ["valid", "flat", "joined", "shifted", "ordinary", "after", "heading"]
)
def test_merged_menu_requires_bar_and_zoom(monkeypatch, kind):
    image = frame()
    if kind != "flat":
        ImageDraw.Draw(image).rectangle((0, 34, 279, 57), fill="gray")
    names = ["File", "Edit", "View", "Help", "Layout"]
    if kind == "heading":
        names[0] = "Home"
    positions = [20, 60, 100, 140, 180]
    if kind == "joined":
        positions[2] = 113
    row = [line(word, x, 40)[0] for word, x in zip(names, positions)]
    # The independent duplicate check scans crops outside the menu row.
    monkeypatch.setattr(
        visual, "_lines", lambda crop: ([row] if crop is image else [], crop.size)
    )
    word = "Layout" if kind == "after" else "Help"
    left = 150 + (6 if kind == "shifted" else 0)
    zoom = visual.Label(word, (left, 60, left + 20, 72), False)
    monkeypatch.setattr(visual, "read_small_label", Mock(return_value=zoom))
    result = visual.read(image, (10, 20), word, menu_root=kind != "ordinary")
    assert result.standalone == (kind == "valid")


@pytest.mark.parametrize("kind", ["valid", "flat", "joined", "shifted"])
def test_flat_menu_needs_gutters_and_enlarged_peers(monkeypatch, kind):
    image = frame()
    if kind != "flat":
        ImageDraw.Draw(image).rectangle((0, 34, 279, 61), fill="gray")
    peers = [
        line(word, x, 40)
        for word, x in zip(("View", "Pick", "New", "More"), (20, 60, 100, 140))
    ]
    hit = visual.Label("New", (110, 50, 130, 62), False)
    zoom = [line(row[0][0], row[0][1].x, 12) for row in peers]
    if kind == "joined":
        zoom[2] += zoom.pop()
    if kind == "shifted":
        zoom[2][0][1].x += 5
    monkeypatch.setattr(visual, "_lines", lambda _: (zoom, (280, 36)))
    assert visual._tab_strip(image, (10, 10), hit, peers, image.size) == (
        kind == "valid"
    )


@pytest.mark.parametrize(
    "case", ["valid", "retry", "letter", "space", "absent", "shifted"]
)
def test_icon_column_needs_glyph_geometry_two_peers_and_zoom(monkeypatch, case):
    image = frame(0)
    icon = line("V", 12, 36)
    icon[0][1].height = 12 if case == "letter" else 20
    rows = [icon + line("Shapes", 40, 40), line("Lines", 40, 64), line("Text", 40, 88)]
    if case == "space":
        rows[2][0][1].x = 70
    if case == "absent":
        rows.pop()

    def reader(view):
        if case == "retry" and view is image:
            return rows[:1], image.size
        return rows, image.size

    monkeypatch.setattr(visual, "_lines", reader)
    zoom = visual.Label("Shapes", (44 if case == "shifted" else 40, 40, 60, 52), False)
    monkeypatch.setattr(visual, "read_small_label", lambda *args: zoom)
    assert visual.read(image, (0, 0), "Shapes").standalone == (
        case in ("valid", "retry")
    )
    assert bool(visual.read(image, (0, 0), "Shapes", verify=True, whole_line=True)) == (
        case in ("valid", "retry")
    )


def test_disclosure_arrow_allows_verification_only(monkeypatch):
    image = frame()
    arrow = line(">", 20)
    arrow[0][1].width = 8
    row = arrow + line("New", 36) + line("Shape", 60)
    monkeypatch.setattr(visual, "_lines", lambda _: ([row], image.size))
    zoom = visual.Label("New Shape", (36, 20, 80, 32), False)
    monkeypatch.setattr(visual, "read_small_label", lambda *args: zoom)
    assert not visual.read(image, (0, 0), "New Shape").standalone
    assert visual.read(image, (0, 0), "New Shape", verify=True, whole_line=True)


@pytest.mark.parametrize("visual_click", [True, False])
def test_only_image_clicks_leave_the_pointer_at_the_menu(monkeypatch, visual_click):
    import ctypes
    from ctypes import wintypes

    from gaia.computer.providers.windows import controls, input_guard

    user = Mock()
    user.GetSystemMetrics.side_effect = {76: 0, 77: 0, 78: 1280, 79: 800}.get
    user.GetAncestor.return_value = 7
    user.GetForegroundWindow.return_value = 7
    user.GetAsyncKeyState.return_value = 0
    user.SendInput.return_value = 3
    positions = iter([(10, 20), (100, 120)])

    def cursor(ptr):
        ptr._obj.x, ptr._obj.y = next(positions)
        return True

    user.GetCursorPos.side_effect = cursor
    win = object.__new__(controls._Win32)
    win.ctypes, win.wt, win.user32 = ctypes, wintypes, user
    bounds = (0, 0, 800, 600)
    monkeypatch.setattr(win, "window_frame", lambda _: bounds)
    monkeypatch.setattr(input_guard, "last_input", lambda: (17, 0))
    assert win.click(100, 120, 7, visual_frame=bounds if visual_click else ()) == 17
    user.SendInput.assert_called_once()
    if visual_click:
        user.SetCursorPos.assert_not_called()
    else:
        user.SetCursorPos.assert_called_once_with(10, 20)


@pytest.mark.parametrize(
    "case", ["valid", "square", "back", "no_edge", "text", "clipped"]
)
def test_planned_submenu_requires_a_right_arrow_and_panel_edge(case):
    image = Image.new("RGB", (160, 90), "#202020")
    draw = ImageDraw.Draw(image)
    if case != "no_edge":
        draw.rectangle((138, 0, 159, 89), fill="#888888")
    for i, height in enumerate([8, 6, 6, 4, 2]):
        x = 129 - i if case == "back" else 125 + i
        if case == "square":
            height = 8
        draw.line((x, 40 - height // 2, x, 39 + height // 2), fill="white")
    if case == "text":
        draw.rectangle((90, 37, 94, 44), fill="white")
    if case == "clipped":
        image = image.crop((0, 0, 130, 90))
    assert visual.submenu_arrow(image, (-50, 80), (-25, 115, 12, 125)) == (
        case == "valid"
    )


@pytest.mark.parametrize("case", ["aligned", "shift", "missing", "duplicate"])
def test_menu_zoom_maps_the_label_back_to_the_original_window(monkeypatch, case):
    image = Image.new("RGB", (640, 440))
    # Target at window-relative (140,120), with a negative monitor origin.
    hit = visual.Label("Shapes", (-60, 170, -40, 180), False)
    rows = [
        line("Shapes", 45 if case == "shift" else 40, 80),
        line("Curve", 40, 101),
        line("Path", 40, 122),
    ]
    if case == "missing":
        rows.pop()
    if case == "duplicate":
        rows.append(line("Shapes", 40, 143))

    def reader(view):
        assert view.size == (960, 680)
        return rows, (240, 170)

    monkeypatch.setattr(visual, "_lines", reader)
    if case == "duplicate":
        with pytest.raises(ComputerError, match="More than one"):
            visual._zoom_menu_column(image, (-200, 50), hit)
    else:
        assert visual._zoom_menu_column(image, (-200, 50), hit) == (case == "aligned")


def test_only_reuse_negative_checkbox_result_on_identical_pixels(monkeypatch):
    from gaia.computer.providers.windows.controls import ControlProvider, WindowInfo

    provider = ControlProvider()
    image = frame(0)
    image.putpixel((26, 20), (0, 0, 0))
    monkeypatch.setattr(
        provider, "_capture_window", lambda _: (image, (0, 0), lambda: None)
    )
    monkeypatch.setattr(
        visual, "read", lambda *args: visual.Label("Item", (40, 20, 70, 32), True)
    )
    probe = Mock(return_value=((), None))
    monkeypatch.setattr(provider, "_visual_checkbox", probe)
    info = WindowInfo(10, 20, "editor", class_name="Custom")

    def look(prior=None):
        return provider._visual_match(info, "Item", ui=Mock(), prior_gutter=prior)

    initial = look()
    assert initial.visual_gutter is not None
    assert look(initial.visual_gutter) == initial
    probe.assert_called_once()
    image.putpixel((27, 20), (0, 0, 0))
    probe.return_value = ((2, 3), 1)
    changed = look(initial.visual_gutter)
    assert changed.visual_gutter is None
    assert changed.visual_toggle == 1
    assert probe.call_count == 2


@pytest.mark.parametrize("variant", ["valid", "shifted", "partial", "missing_zoom"])
def test_short_status_needs_three_aligned_observations(monkeypatch, variant):
    image = frame(0)
    first = line("AU")
    if variant == "partial":
        first += line("items", 70)
    reader = Mock(
        side_effect=[
            ([first], image.size),
            ([line("All", 45 if variant == "shifted" else 40)], image.size),
        ]
    )
    monkeypatch.setattr(visual, "_lines", reader)
    zoom = (
        None
        if variant == "missing_zoom"
        else visual.Label("All", (40, 20, 60, 32), False)
    )
    monkeypatch.setattr(visual, "read_small_label", lambda *args: zoom)
    assert bool(visual.read(image, (0, 0), "All", whole_line=True, verify=True)) == (
        variant == "valid"
    )


@pytest.mark.parametrize(
    "case", ["panel", "plain", "upper", "wide", "gap", "two", "flat"]
)
def test_only_menu_requests_distinguish_a_lower_disclosure_caption(monkeypatch, case):
    image = frame(0)
    command = line("Add", 60, 40)
    y = 80 if case == "upper" else 214
    icon = line(">" if case != "plain" else "X", 20, y)
    icon[0][1].width = 16 if case == "wide" else 8
    panel = icon + line("Add", 36, y) + line("Shape", 80 if case == "gap" else 60, y)
    rows = [command, panel]
    if case == "two":
        rows.append(line("Add", 140, 40))
    monkeypatch.setattr(visual, "_lines", lambda _: (rows, image.size))
    monkeypatch.setattr(visual, "_tab_strip", lambda *_: case != "flat")
    with pytest.raises(ComputerError, match="More than one"):
        visual.read(image, (0, 0), "Add")
    if case == "panel":
        assert visual.read(image, (0, 0), "Add", menu_root=True).rect == (
            60,
            40,
            80,
            52,
        )
    else:
        with pytest.raises(ComputerError, match="More than one"):
            visual.read(image, (0, 0), "Add", menu_root=True)
