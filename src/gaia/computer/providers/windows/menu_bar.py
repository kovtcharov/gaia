# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Verify a conventional menu bar when Windows exposes only the system menu."""

import re
import time

from gaia.computer.errors import Refused

from . import visual


def label(frame, origin, query):
    """Read a whole bar first, then re-read only the isolated title at high zoom."""
    if not re.fullmatch("[A-Za-z][A-Za-z-]{1,24}", query):
        return None
    area = frame.crop((0, 0, min(1344, frame.width), min(152, frame.height // 4)))
    if area.width < 225 or area.height < 50:
        return None
    lines, size = visual._lines(area)
    hit = visual.match(lines, query, origin, area.size, size)
    if not hit:
        return None
    left, top, right, bottom = hit.rect
    height = bottom - top
    if not 8 <= height <= 36 or not height <= top - origin[1] <= 6 * height:
        return None
    sx, sy = area.width / size[0], area.height / size[1]
    words = sorted(
        (box.x * sx, (box.x + box.width) * sx, word.casefold())
        for line in lines
        for word, box in line
        if abs((box.y + box.height / 2) * sy + origin[1] - (top + bottom) / 2)
        <= height * 0.45
    )
    names = [w[2] for w in words]
    if (
        not 4 <= len(words) <= 24
        or words[0][0] > 3 * height
        or words[-1][1] >= area.width - 2
        or names[:2] != ["file", "edit"]
        or names[-1] != "help"
        or names.count(query.casefold()) != 1
        or any(
            not height * 0.6 <= y[0] - x[1] <= 4 * height
            for x, y in zip(words, words[1:])
        )
    ):
        return None
    pad = max(3, height // 2)
    rect = (left - pad, top - pad, right + pad, bottom + pad)
    second = visual.read_small_label(frame, origin, rect, query)
    if not second or max(abs(a - b) for a, b in zip(hit.rect, second.rect)) > 3:
        return None
    return hit.rect


def _has_rows(image, size):
    """Verify three aligned text rows, without treating them as click targets."""
    area = image.crop((0, 0, min(image.width, 24 * size), min(image.height, 12 * size)))
    lines, scaled = visual._lines(area)
    sx, sy = area.width / scaled[0], area.height / scaled[1]
    rows = []
    for line in lines:
        # The leading icon can be read as a bullet or a single letter.
        # Numbered styles and document names are valid dropdown contents.
        for i, (word, box) in enumerate(line):
            if len(word) < 2 or not any(c.isalpha() for c in word):
                continue
            if box.x * sx <= 6 * size and size / 2 <= box.height * sy <= 2 * size:
                text = " ".join(w for w, _ in line[i:]).casefold()
                rows.append((box.y * sy, box.x * sx, text))
            break
    rows.sort()
    for start, left, text in rows:
        if start > 4 * size:
            break
        seen = {text}
        previous = start
        for y, x, label in rows:
            if abs(x - left) > size / 2 or label in seen:
                continue
            if size <= y - previous <= 3.5 * size:
                seen.add(label)
                if len(seen) == 3:
                    return True
                previous = y
    return False


def capture_surface(target, verify, *, popup):
    """Allow the same new popup to paint without repeating any input."""
    from .windows import BlankWindowFrame

    for attempt in range(3):
        verify()
        try:
            return visual.capture(target)
        except BlankWindowFrame:
            if not popup or attempt == 2:
                raise
            time.sleep(0.12 * (attempt + 1))


def popup(win, hwnd, rect):
    """Identify one visible dropdown attached to this label on this window."""
    # No popup handle is evidence of a closed menu only for a toolkit
    # known to create a separate window. An inline menu could still be open.
    pid = win.pid(hwnd)
    if not pid or win.class_name(hwnd) != "SALFRAME":
        raise Refused("Cannot verify this menu's state.")

    def owned():
        return win.top_windows(process_id=pid, owned_by=hwnd)

    windows = owned()
    if not windows:
        return 0
    if len(windows) != 1 or win.foreground() != hwnd:
        raise Refused("Cannot verify this menu's state.")
    child = windows[0]
    left, top, right, bottom = rect
    size = bottom - top
    frame = win.window_frame(child)
    x, y, width, height = frame

    def check():
        if (
            win.foreground() != hwnd
            or win.pid(hwnd) != pid
            or win.class_name(hwnd) != "SALFRAME"
            or win.pid(child) != pid
            or win.class_name(child) != "SALTMPSUBFRAME"
            or win.owner(child) != hwnd
            or win.window_frame(child) != frame
            or not win.is_visible(child)
        ):
            raise Refused("The menu is covered or moved.")

    check()
    # Activation can show a one-line toolbar tip at the old pointer. Its
    # top must be well below the bar and its height too small for a menu.
    # Reject tips on the target, other dropdowns and mixed popup sets.
    if (
        0 < height <= 2.5 * size
        and 0 < width <= 36 * size
        and bottom + 2 * size < y <= bottom + 8 * size
        and owned() == windows
    ):
        check()
        return 0
    # A floating window beside the label or a dropdown under its neighbor
    # cannot establish this menu's expanded state.
    if not (
        -2 <= left - x <= 2 * size
        and bottom - 2 <= y <= bottom + 2 * size
        and 4 * size <= width <= 900
        and 4 * size <= height <= 1800
    ):
        raise Refused("Cannot verify this menu's state.")
    image, origin = capture_surface(child, check, popup=True)
    if (
        (*origin, *image.size) != frame
        or not _has_rows(image, size)
        or owned() != windows
    ):
        raise Refused("Cannot verify this menu's state.")
    check()
    return child
