# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Match a requested label locally in a granted window. Never return its OCR transcript."""

import asyncio
import math
import re
from dataclasses import dataclass
from typing import Tuple

from gaia.computer.errors import ComputerError


@dataclass(frozen=True)
class Label:
    text: str
    rect: Tuple[int, int, int, int]
    standalone: bool
    above: str = ""
    radio_group: tuple = ()
    missing_at: int = 0


def label_outline(frame, origin, rect):
    """Fingerprint unchanged text and find a tight four-sided accent outline."""

    from hashlib import blake2s

    l, t, r, b = (coord - origin[i % 2] for i, coord in enumerate(rect))
    if not (
        0 <= l < r <= frame.width
        and 0 <= t < b <= frame.height
        and 6 <= b - t <= 80
        and 5 <= r - l <= 600
    ):
        return b"", ()
    digest = blake2s(frame.crop((l, t, r, b)).tobytes(), digest_size=12).digest()
    px = frame.load()
    mid = (l + r) // 2
    pad = min(80, 2 * (b - t))
    for top in range(t - 1, max(-1, t - pad), -1):
        color = px[mid, top]
        if not isinstance(color, tuple) or max(color[:3]) - min(color[:3]) < 65:
            continue
        if px[l, top] != color or px[r - 1, top] != color:
            continue
        left, right = l, r - 1
        while left > 0 and l - left < 600 and px[left - 1, top] == color:
            left -= 1
        while (
            right < frame.width - 1 and right - r < 600 and px[right + 1, top] == color
        ):
            right += 1
        if left >= l or right < r or right - left > 800:
            continue
        # A highlighted column header can meet the side strokes at
        # antialiased corners. Permit one blended pixel on each side.
        start = top + 1
        if (
            top + 2 < t
            and left > 0
            and right + 1 < frame.width
            and px[left - 1, top + 2] == px[right + 1, top + 2] == color
            and px[left - 1, top] == px[right + 1, top]
            and max(abs(a - bb) for a, bb in zip(px[left - 1, top], color)) <= 32
        ):
            left -= 1
            right += 1
            start = top + 2
        for bottom in range(b, min(frame.height, b + pad)):
            if px[mid, bottom] != color or bottom - top > 5 * (b - t):
                continue
            # A resize handle can interrupt both lower-right edges by one pixel.
            if not all(px[x, top] == color for x in range(left + 1, right)):
                continue
            if not all(px[left, y] == color for y in range(start, bottom + 1)):
                continue
            gaps = [right - x for x in range(left, right + 1) if px[x, bottom] != color]
            side = [
                bottom - y for y in range(start, bottom + 1) if px[right, y] != color
            ]
            if (gaps or side) and not (
                len(gaps) == len(side) == 1 and gaps == side and 2 <= gaps[0] <= 8
            ):
                continue
            if px[mid, t] == color or px[mid, b - 1] == color:
                continue
            return digest, (left, top, right, bottom)
    return digest, ()


def checkbox_pixels(frame, origin, label):
    """Read a square and check mark beside an already clickable OCR label.

    The box is evidence only. Coordinates are window-relative so moving a
    window does not look like a state change. Unknown artwork yields None.
    """
    return _choice_pixels(frame, origin, label, radio=False)


def _choice_pixels(frame, origin, label, *, radio):
    if not label.standalone:
        return None
    l, t, _, b = label.rect
    height = b - t
    right = l - origin[0] - 2
    cy = (t + b) // 2 - origin[1]
    if not 9 <= height <= 60 or right < height or not 0 <= cy < frame.height:
        return None
    left = max(0, right - 3 * height)
    top, bottom = max(0, cy - height), min(frame.height, cy + height)
    if right > frame.width:
        return None
    patch = frame.crop((left, top, right, bottom)).convert("RGB")
    w, h = patch.size
    px = patch.load()

    def contrast(a, b):
        return max(abs(a[i] - b[i]) for i in range(3))

    # Measure against the gutter beside the caption, including on hover.
    bg = px[w - 1, cy - top]
    ink = [(x, y) for y in range(h) for x in range(w) if contrast(px[x, y], bg) >= 48]
    if not ink:
        return None
    # Follow the nearest edge crossing the caption midline. A separate
    # focus rectangle can run along both axes of this same crop.
    midline = [i for i, j in ink if j == cy - top]
    if not midline:
        return None
    pending = [(max(midline), cy - top)]
    remaining = set(ink)
    component = []
    while pending:
        i, j = pending.pop()
        if (i, j) not in remaining:
            continue
        remaining.remove((i, j))
        component.append((i, j))
        pending.extend(((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)))
        if radio:
            # Thin rings can connect only at diagonal pixels.
            pending.extend(
                ((i - 1, j - 1), (i + 1, j - 1), (i - 1, j + 1), (i + 1, j + 1))
            )
    xs, ys = zip(*component)
    x, y = min(xs), min(ys)
    width, size = max(xs) - x + 1, max(ys) - y + 1
    if (
        not max(11, 0.7 * height) <= size <= 1.8 * height
        or abs(width - size) > max(1, size // 10)
        or abs(y + size / 2 + top - cy) > height * 0.32
        or w - x - width > height
    ):
        return None
    if radio:
        # An annulus has an inked rim, clear corners, a clear gap and
        # either a compact solid dot or a completely empty centre.
        if width < 14 or size < 14:
            return None
        sectors = set()
        core = []
        for i in range(width):
            for j in range(size):
                dx = (2 * i + 1) / width - 1
                dy = (2 * j + 1) / size - 1
                radius = math.hypot(dx, dy)
                marked = contrast(px[x + i, y + j], bg) >= 48
                if marked and (radius > 1.09 or 0.62 <= radius <= 0.69):
                    return None
                if marked and radius > 0.75:
                    sectors.add(int((math.atan2(dy, dx) + math.pi) * 12 / math.pi) % 24)
                if radius < 0.29:
                    core.append(marked)
        if len(sectors) != 24 or not core or (any(core) and not all(core)):
            return None
        return left + x, top + y, width, size, int(all(core))
    # Require four long edges. A radio button, an underline or isolated
    # text strokes must not count as the unchecked state.
    edges = ([px[x + i, y + j] for i in range(width)] for j in (0, size - 1))
    sides = ([px[x + i, y + j] for j in range(size)] for i in (0, width - 1))
    for edge in (*edges, *sides):
        if sum(contrast(v, bg) >= 48 for v in edge) < 0.70 * len(edge):
            return None
    box = (left + x, top + y, width, size)
    fill = px[x + width // 2, y + size // 6]
    margin = max(2, size // 7)
    glyph = [
        (i / width, j / size)
        for j in range(margin, size - margin)
        for i in range(margin, width - margin)
        if contrast(px[x + i, y + j], fill) >= 60
    ]
    if not glyph:
        return (*box, 0) if contrast(fill, bg) < 32 else None
    # The mark has a short descending stroke and a longer rising stroke.
    # A solid fill, focus outline, dash or X is not a check.
    if not 0.025 <= len(glyph) / (width * size) <= 0.24:
        return None
    if not all(
        any(abs(i - u) < 0.105 and abs(j - v) < 0.115 for i, j in glyph)
        for u, v in ((0.22, 0.50), (0.40, 0.69), (0.61, 0.49), (0.77, 0.32))
    ):
        return None
    if any(abs(j - (0.7 - abs(i - 0.41))) > 0.20 for i, j in glyph):
        return None
    return (*box, 1)


async def _recognize(image):
    from winrt.windows.graphics.imaging import (
        BitmapAlphaMode,
        BitmapPixelFormat,
        SoftwareBitmap,
    )
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter

    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise ComputerError("Windows has no OCR language installed for this profile.")
    scale = min(
        2, 2200 / max(image.size), OcrEngine.max_image_dimension / max(image.size)
    )
    scaled = image.resize(tuple(max(1, round(d * scale)) for d in image.size))
    writer = DataWriter()
    writer.write_bytes(scaled.tobytes("raw", "BGRX"))
    bitmap = SoftwareBitmap.create_copy_from_buffer(
        writer.detach_buffer(),
        BitmapPixelFormat.BGRA8,
        *scaled.size,
        BitmapAlphaMode.IGNORE,
    )
    try:
        result = await engine.recognize_async(bitmap)
        return [
            [(word.text, word.bounding_rect) for word in line.words]
            for line in result.lines
        ], scaled.size
    finally:
        bitmap.close()
        writer.close()


def match(lines, query, origin, size, scaled):
    """Only a unique, complete line is clickable. A substring is evidence only."""
    terms = query.casefold().split()
    if not terms:
        return None
    matches = []
    for line in lines:
        for start in range(len(line) - len(terms) + 1):
            span = line[start : start + len(terms)]
            if [text.casefold() for text, _ in span] != terms:
                continue
            if matches:
                raise ComputerError(
                    "More than one visual match. Specify a longer label."
                )
            boxes = [box for _, box in span]
            sx, sy = size[0] / scaled[0], size[1] / scaled[1]
            left = math.floor(min(b.x for b in boxes) * sx)
            top = math.floor(min(b.y for b in boxes) * sy)
            right = math.ceil(max(b.x + b.width for b in boxes) * sx)
            bottom = math.ceil(max(b.y + b.height for b in boxes) * sy)
            if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
                raise ComputerError("The visual match was outside the captured window.")
            x, y = origin
            standalone = len(span) == len(line) and all(
                b.x - (a.x + a.width) <= max(a.height, b.height)
                for a, b in zip(boxes, boxes[1:])
            )
            matches.append(
                Label(
                    " ".join(text for text, _ in span),
                    (x + left, y + top, x + right, y + bottom),
                    standalone,
                )
            )
    return matches[0] if matches else None


def _lines(image):
    from gaia.computer.providers.windows._com import COM

    try:
        lines, scaled = COM.call(
            lambda: asyncio.run(asyncio.wait_for(_recognize(image), timeout=3)),
            timeout=4,
        )
    except (ImportError, OSError, RuntimeError, asyncio.TimeoutError) as exc:
        raise ComputerError(f"Windows could not read the window image: {exc}") from exc
    return lines, scaled


class LabelPreview:
    """Reuse one successful OCR match during a single pointer preview."""

    def __init__(self):
        self._last = None

    def locate(self, hwnd, image, origin, query, menu_root):
        import hashlib

        # Include the whole window. A second matching label anywhere in it
        # invalidates the target. Do not hold pixels or an OCR transcript.
        key = (
            hwnd,
            origin,
            image.size,
            image.mode,
            query,
            menu_root,
            hashlib.sha256(image.tobytes()).digest(),
        )
        previous = self._last
        if previous is not None and previous[0] == key:
            return previous[1]
        self._last = None
        hit = read(image, origin, query, menu_root=menu_root)
        if hit and hit.standalone:
            self._last = key, hit
        return hit


def menu_selection(before, after, origin, rect, name):
    """Verify a new heading or breadcrumb, never the still-open menu item."""
    from PIL import ImageChops

    if before.size != after.size:
        return None
    lines, scaled = _lines(after)
    # A property caption may repeat the name inside a longer phrase.
    # Only headings and breadcrumb endings count. Keep duplicate evidence
    # ambiguous, and never use this filtered search to target a click.
    count = len(name.split())
    candidates = []
    for line in lines:
        if len(line) == count:
            candidates.append(line)
        elif len(line) > count + 1 and line[-count - 1][0] in {">", "›", "»"}:
            candidates.append(line[-count:])
    hit = match(candidates, name, origin, after.size, scaled)
    if not hit or not hit.standalone:
        return None
    left, top, right, bottom = rect
    x, y, r, b = hit.rect
    margin = max(4, (bottom - top) // 2)
    if not (
        r + margin <= left
        or x >= right + margin
        or b + margin <= top
        or y >= bottom + margin
    ):
        return None
    ox, oy = origin
    for x, y, r, b in (rect, hit.rect):
        box = (x - ox, y - oy, r - ox, b - oy)
        change = ImageChops.difference(
            before.crop(box).convert("L"), after.crop(box).convert("L")
        )
        if sum(change.histogram()[32:]) < max(4, change.width * change.height // 20):
            return None
    return hit


def radio_transition(before, after, name):
    """Require the same choices and exactly one selection moving to the target."""
    return (
        len(before) == len(after)
        and sum(box[-1] for _, box in before) == 1
        and sum(box[-1] for _, box in after) == 1
        and any(text == name and not box[-1] for text, box in before)
        and all(
            old == new
            and bool(current[-1]) == (new == name)
            and all(abs(a - b) <= 2 for a, b in zip(prior[:4], current[:4]))
            for (old, prior), (new, current) in zip(before, after)
        )
    )


def radio_labels(image, origin, lines=None, scaled=None):
    """Return aligned groups with exactly one selected option, in window pixels."""
    if lines is None:
        lines, scaled = _lines(image)
    if len(lines) > 256:
        return
    candidates = []
    for line in lines:
        if not 1 <= len(line) <= 7:
            continue
        # Windows OCR often includes the ring in the line. Strip a single
        # candidate glyph only when an actual ring occupies that position.
        prefix = len(line) > 1 and line[0][0] in ("O", "o", "0", "@", "•", "○", "◉")
        words = line[1:] if prefix else line
        name = " ".join(word for word, _ in words)
        if not 2 <= len(name) <= 48 or not any(c.isalpha() for c in name):
            continue
        if not all(c.isalnum() or c in " &-+/" for c in name):
            continue
        try:
            label = match(lines, name, origin, image.size, scaled)
        except ComputerError:
            continue
        if not label or (not prefix and not label.standalone):
            continue
        if prefix:
            label = match([words], name, origin, image.size, scaled)
            if not label.standalone:
                continue
        box = _choice_pixels(image, origin, label, radio=True)
        if not box:
            continue
        if prefix:
            glyph = line[0][1]
            cx = (glyph.x + glyph.width / 2) * image.width / scaled[0]
            if abs(cx - box[0] - box[2] / 2) > box[2] / 3:
                continue
        candidates.append((label, box))
        if len(candidates) > 12:
            return
    if not candidates:
        return
    captions = list(_short_labels(image, origin, lines, scaled))
    groups = []
    for label, box in sorted(candidates, key=lambda pair: pair[1][1]):
        x, y, w, h, _ = box
        for group in groups:
            _, prev = group[-1]
            if (
                abs(prev[0] - x) <= 2
                and abs(prev[2] - w) <= 2
                and abs(prev[3] - h) <= 2
                and h < y - prev[1] <= 4 * h
                and not any(
                    prev[1] + prev[3] <= text.rect[1] - origin[1]
                    and text.rect[3] - origin[1] <= y
                    and x - h <= text.rect[0] - origin[0] <= x + 2 * w
                    for text in captions
                )
            ):
                group.append((label, box))
                break
        else:
            groups.append([(label, box)])
    for group in groups:
        if len(group) < 2 or sum(box[-1] for _, box in group) != 1:
            continue
        evidence = tuple((item.text, box) for item, box in group)
        for item, box in group:
            yield Label(item.text, item.rect, True, radio_group=evidence), box


def checkbox_labels(image, origin):
    """Locate checkbox and radio settings without exporting a transcript."""
    lines, scaled = _lines(image)
    radios = list(radio_labels(image, origin, lines, scaled))
    yield from radios
    boxes = list(
        _checkbox_candidates(
            image,
            origin,
            lines,
            scaled,
            retry=True,
            skip={label.rect for label, _ in radios},
        )
    )
    if not boxes:
        return
    # Surface nearby heading text as context only. It must never identify
    # a click target or change the exact caption used for verification.
    labels = list(_short_labels(image, origin, lines, scaled))
    previous = None
    for label, box in sorted(boxes, key=lambda pair: pair[1][1]):
        x = box[0] + origin[0]
        y = box[1] + origin[1]
        h = box[3]
        above = [
            item.text
            for item in labels
            if abs(item.rect[0] - x) <= h
            and 0 < y - item.rect[3] <= 4 * h
            and item.rect[3] - item.rect[1] >= h * 0.85
            and item.text != label.text
        ]
        heading = above[0] if len(above) == 1 else ""
        if not above and previous:
            prior, px, py, ph = previous
            # Continue a tight column only while the alignment, scale and
            # empty gap still support it. An intervening caption breaks it.
            if (
                prior.above
                and abs(px - x) <= 2
                and abs(prior.rect[0] - label.rect[0]) <= 3
                and abs(ph - h) <= 2
                and ph < y - py <= 4 * ph
                and not any(
                    py + ph <= other.rect[1] < y
                    and x - h <= other.rect[0] <= max(prior.rect[2], label.rect[2])
                    and other.rect != label.rect
                    for other in labels
                )
            ):
                heading = prior.above
        if heading:
            label = Label(label.text, label.rect, label.standalone, heading)
        previous = label, x, y, h
        yield label, box


def _checkbox_candidates(image, origin, lines, scaled, *, retry, skip=()):
    incomplete = []
    seen = set()
    # Limit both the comparison work and the number of visual references.
    # Keep the entire OCR result for duplicate detection even at the limit.
    if len(lines) > 256:
        return
    count = 0
    for line in lines:
        if not 1 <= len(line) <= 6:
            continue
        name = " ".join(word for word, _ in line)
        if not 2 <= len(name) <= 48 or not any(c.isalpha() for c in name):
            continue
        if not all(c.isalnum() or c in " &-+/" for c in name):
            continue
        try:
            label = match(lines, name, origin, image.size, scaled)
        except ComputerError:
            # Ambiguous or invalid coordinates cannot produce a target.
            continue
        if label and label.standalone and label.rect not in skip:
            box = checkbox_pixels(image, origin, label)
            if box:
                seen.add(box[:4])
                yield label, box
                count += 1
                if count >= 12:
                    return
            elif retry and max(image.size) <= 2200:
                # A missing first letter leaves glyph ink in the apparent
                # gap immediately before the word. Re-read once at higher
                # contrast, never synthesize or fuzzy-match the caption.
                l, t, r, b = label.rect
                x, y = l - origin[0], t - origin[1]
                h = b - t
                if 9 <= h <= 60 and x > h:
                    strip = image.crop((x - h, y, x - 1, y + h))
                    lo, hi = strip.convert("L").getextrema()
                    if hi - lo >= 48:
                        incomplete.append((l, t, r, b, name.casefold()))
    if not incomplete:
        return
    pixels = _normalized_labels(image)
    extra, size = _lines(pixels)
    for label, box in _checkbox_candidates(image, origin, extra, size, retry=False):
        if box[:4] in seen:
            continue
        l, t, r, b = label.rect
        if not any(
            0 < x - l <= base - y
            and abs(t - y) <= 2
            and abs(r - end) <= 2
            and abs(b - base) <= 2
            and len(label.text.casefold()) > len(fragment)
            and label.text.casefold().endswith(fragment)
            for x, y, end, base, fragment in incomplete
        ):
            continue
        # The primary pass must not contain a conflicting occurrence.
        words = label.text.casefold().split()
        if any(
            words == [w.casefold() for w, _ in line[i : i + len(words)]]
            for line in lines
            for i in range(len(line) - len(words) + 1)
        ):
            continue
        yield label, box
        count += 1
        if count >= 12:
            return


def overview(image, origin, *, menu=False, column=False):
    """Locate short label candidates. Keep paragraphs and raw pixels local."""
    yield from _short_labels(image, origin, *_lines(image), menu=menu, column=column)


def nearby_labels(image, origin, point, *, popup=False):
    """Bound the OCR work and retain screen coordinates."""
    x, y = point
    ox, oy = origin
    left, top = max(x - 320, ox), max(y - 320, oy)
    right = min(x + 320, ox + image.width)
    bottom = min(y + 320, oy + image.height)
    if popup:
        # A separate, owner-verified menu can extend well below the cursor.
        top, bottom = oy, min(oy + image.height, oy + 900)
    area = image.crop((left - ox, top - oy, right - ox, bottom - oy))
    return list(overview(area, (left, top), menu=True))


def new_label_column(before, after, point, *, submenu=False):
    """One newly visible group aligned near the click, never an isolated redraw."""
    x, y = point
    known = {label.text.casefold() for label in before}
    groups = []
    for row in sorted(after, key=lambda label: label.rect[1]):
        left, top, _, bottom = row.rect
        if row.text.casefold() in known or not re.fullmatch(
            r"[A-Za-z][A-Za-z &'’-]{1,35}(?:\?|\.\.\.|…)?", row.text
        ):
            continue
        for group in groups:
            prev = group[-1].rect
            height = max(bottom - top, prev[3] - prev[1])
            if (
                abs(group[0].rect[0] - left) <= max(4, height // 2)
                and height <= top - prev[1] <= 4 * height
            ):
                group.append(row)
                break
        else:
            groups.append([row])
    reach = 320 if submenu else 128
    hits = [
        group
        for group in groups
        if len(group) >= 3
        and len({row.text.casefold() for row in group}) == len(group)
        and any(
            row.rect[0] - reach <= x <= row.rect[2] + reach
            and abs(row.rect[1] - y) <= 96
            for row in group
        )
    ]
    if len(hits) != 1:
        return ()
    if submenu:
        return tuple(hits[0]) if len(hits[0]) <= 32 else ()
    return tuple(hits[0][:16])


def submenu_column(before, after, point, image, origin, parent_image):
    """Read a drawn flyout on either side, excluding its leading icon gutter."""
    from PIL import ImageChops

    group = new_label_column(before, after, point, submenu=True)
    if not group:
        return ()
    ox, oy = origin
    start = group[0].rect[0]
    if abs(start - point[0]) < 24:
        return ()
    left = max(start - 4, ox)
    right = min(ox + image.width, start + 300)
    if start < point[0]:
        # Quantize the crop so minor pointer shifts do not change OCR scaling.
        right = min(right, left + ((point[0] - left + 8) // 16) * 16)
    top = max(oy, group[0].rect[1] - 96)
    bottom = min(oy + image.height, group[-1].rect[3] + 160)
    region = (left - ox, top - oy, right - ox, bottom - oy)
    area = image.crop(region)
    changes = ImageChops.difference(
        area.convert("L"), parent_image.crop(region).convert("L")
    )
    rows = list(group)
    for row in overview(area, (left, top), menu=True, column=True):
        x, y, _, end = row.rect
        if abs(x - start) > 4:
            continue
        # Retain the first pass where the second missed an existing line.
        for i, old in enumerate(rows):
            if y < old.rect[3] and old.rect[1] < end:
                if row.text.replace(" ", "") == old.text.replace(" ", ""):
                    rows[i] = row
                break
        else:
            rows.append(row)
    result = new_label_column(before, rows, point, submenu=True)
    for row in result:
        x, y, r, b = row.rect
        if changes.crop((x - left, y - top, r - left, b - top)).getextrema()[1] < 32:
            return ()
    return result


def _word_gap(image, boxes, sx, top, bottom):
    """Look for actual ink between OCR boxes, excluding the two word edges."""
    for i, (a, b) in enumerate(zip(boxes, boxes[1:]), 1):
        start = math.ceil((a.x + a.width) * sx) + 1
        end = math.floor(b.x * sx) - 1
        if end - start < max(5, (bottom - top) * 0.6):
            continue
        gap = image.crop((start, top, end, bottom)).convert("L")
        lo, hi = gap.getextrema()
        if hi - lo >= 80:
            return i
    return 0


def read_menu_gap(image, origin, label):
    """Accept one short insertion only at the detected gap. Never use it for input."""
    from gaia.computer.providers.windows import icons

    x, y = origin
    left, top, right, bottom = label.rect
    box = (
        max(0, left - x - 5),
        max(0, top - y - 5),
        min(image.width, right - x + 5),
        min(image.height, bottom - y + 5),
    )
    crop = image.crop(box)
    crop = crop.resize((2 * crop.width, 2 * crop.height))
    answer = icons._read_image(
        crop,
        "Transcribe this single menu label verbatim. Include every short word. "
        "Return only the text, no quotes or commentary.",
        box=False,
    )
    words = label.text.split()
    seen = answer.split() if isinstance(answer, str) else []
    i = label.missing_at
    if len(seen) == len(words) + 1 and 0 < i < len(words):
        inserted = seen.pop(i)
        if re.fullmatch(r"[A-Za-z]{1,3}", inserted) and seen == words:
            words.insert(i, inserted)
            return " ".join(words)
    raise ComputerError("Could not verify the missing word in a menu option.")


def _short_labels(image, origin, lines, scaled, *, menu=False, column=False):
    sw, sh = scaled
    x, y = origin
    sx, sy = image.width / sw, image.height / sh
    for line in lines:
        if not 1 <= len(line) <= 5:
            continue
        words, boxes = zip(*line)
        # The OCR engine sometimes splits a single word between letters.
        # Only join lowercase fragments in an isolated, aligned menu column.
        if column and len(words) > 1:
            text = words[0]
            for word, prev, cur in zip(words[1:], boxes, boxes[1:]):
                gap = cur.x - (prev.x + prev.width)
                if not (
                    word[:1].islower() and 0 <= gap < min(prev.height, cur.height) / 5
                ):
                    text += " "
                text += word
        else:
            text = " ".join(" ".join(words).split())
        if not 2 <= len(text) <= 40 or not any(c.isalpha() for c in text):
            continue
        # Repeated swatches and segmented dividers often become "OOOOOO".
        if re.search(r"(.)\1{3,}", text.casefold().replace(" ", "")):
            continue
        if any(len(word) > 20 for word in words) or not all(
            c.isalnum() or c in " &+/-'’()" or (menu and c in "?.…") for c in text
        ):
            continue
        if any(
            b.x - a.x - a.width > 2 * max(a.height, b.height)
            for a, b in zip(boxes, boxes[1:])
        ):
            continue
        left = math.floor(min(b.x for b in boxes) * sx)
        top = math.floor(min(b.y for b in boxes) * sy)
        right = math.ceil(max(b.x + b.width for b in boxes) * sx)
        bottom = math.ceil(max(b.y + b.height for b in boxes) * sy)
        if 0 <= left < right <= image.width and 0 <= top < bottom <= image.height:
            yield Label(
                text,
                (x + left, y + top, x + right, y + bottom),
                False,
                missing_at=_word_gap(image, boxes, sx, top, bottom) if menu else 0,
            )


def _check_small_labels(gray, origin, hit):
    """Magnify isolated fine print outside a proposed target. Veto only."""
    from difflib import SequenceMatcher

    from PIL import ImageChops, ImageOps

    # Horizontal edges locate text bands without running OCR over another
    # full-sized frame. Ignore the wraparound column from ImageChops.offset.
    edges = ImageChops.difference(gray, ImageChops.offset(gray, 1, 0))
    edges = edges.point([0] * 6 + [255] * 250)
    edges.paste(0, (0, 0, 1, gray.height))
    above = hit.rect[1] - origin[1]
    below = hit.rect[3] - origin[1]
    wanted = hit.text.casefold().split()
    budget = 3
    top = 0
    for end, ink in enumerate(edges.getprojection()[1] + [0]):
        if ink:
            continue
        start, top = top, end + 1
        if not 4 <= end - start <= 11 or (start < below and end > above):
            continue
        box = edges.crop((0, start, gray.width, end)).getbbox()
        if not box or not 8 <= box[2] - box[0] <= 320:
            continue
        crop = gray.crop(
            (
                max(0, box[0] - 12),
                max(0, start - 10),
                min(gray.width, box[2] + 12),
                min(gray.height, end + 10),
            )
        )
        lo, hi = crop.getextrema()
        if hi - lo > 180:
            continue
        # A narrow word alone can be mistaken for noise. Add neutral
        # margins without capturing unrelated text next to the band.
        zoom = ImageOps.autocontrast(crop).convert("RGB")
        if zoom.width < 96:
            zoom = ImageOps.expand(
                zoom, border=((97 - zoom.width) // 2, 0), fill=zoom.getpixel((0, 0))
            )
        rows, _ = _lines(zoom.resize((zoom.width * 2, zoom.height * 2)))
        budget -= 1
        # If OCR discarded the entire strip, use another scale within
        # the same fixed call budget. Only allow a near match to veto.
        retry = not any(rows) and budget > 0
        if retry:
            rows, _ = _lines(zoom.resize((zoom.width * 3, zoom.height * 3)))
            budget -= 1
        for row in rows:
            words = [word.casefold() for word, _ in row]
            for i in range(len(words) - len(wanted) + 1):
                span = words[i : i + len(wanted)]
                if span == wanted or (
                    len(hit.text) >= (4 if retry else 6)
                    and SequenceMatcher(None, " ".join(span), " ".join(wanted)).ratio()
                    >= (0.75 if retry else 0.78)
                ):
                    raise ComputerError(
                        "More than one visual match. Specify a longer label."
                    )
        if not budget:
            break


def _normalized_labels(image):
    from PIL import ImageOps

    normalized = ImageOps.autocontrast(image.convert("L"), cutoff=0.05).convert("RGB")
    if max(image.size) < 1100:
        normalized = normalized.resize((image.width * 2, image.height * 2))
    return normalized


def _dropdown_status(image, origin, query, lines, scaled):
    """Confirm a multiword value beside a small chevron, never a click target."""
    count = len(query.split())
    if count < 2:
        return None
    candidates = []
    for line in lines:
        if len(line) == count + 1 and line[0][0] in (">", "›", "▸"):
            arrow, first = line[0][1], line[1][1]
            if (
                0 < arrow.width <= 0.8 * first.height
                and 0.6 * first.height <= arrow.height <= 1.3 * first.height
                and 0 <= first.x - arrow.x - arrow.width <= first.height
            ):
                candidates.append(line[1:])
            continue
        for end, (text, arrow) in enumerate(line):
            if text != "v" or end < count:
                continue
            span = line[end - count : end]
            last = span[-1][1]
            if not (
                0 < arrow.height <= 0.75 * last.height
                and 0 <= arrow.x - last.x - last.width <= last.height
            ):
                continue
            if (
                end + 1 < len(line)
                and line[end + 1][1].x - arrow.x - arrow.width < last.height
            ):
                continue
            # Icons can be recognized as punctuation and single stray glyphs.
            if any(
                not re.fullmatch(r"v|[A-Za-z]?[^\w\s_]*[_:\-•]+", token)
                for token, _ in line[: end - count]
            ):
                continue
            candidates.append(span)
    hit = match(candidates, query, origin, image.size, scaled)
    if not hit or not hit.standalone:
        return None
    left, top, right, bottom = hit.rect
    zoom = read_small_label(
        image, origin, (left - 5, top - 5, right + 5, bottom + 5), query
    )
    if zoom and all(abs(a - b) <= 2 for a, b in zip(hit.rect, zoom.rect)):
        return hit
    return None


def submenu_arrow(image, origin, rect):
    """Look for a small right-pointing triangle between a label and the menu edge."""
    x, y = origin
    l, t, r, b = rect
    h = b - t
    left, top = r - x + 2, t - y
    if not (
        7 <= h <= 36
        and 0 <= l - x < left < image.width
        and 0 <= top <= image.height - h
    ):
        return False
    strip = image.crop((left, top, min(image.width, left + 24 * h), top + h)).convert(
        "L"
    )
    if strip.width < 2 * h:
        return False
    pixels = strip.load()
    base = pixels[0, h // 2]
    # Reject intervening text, unrelated icons or a column boundary.
    active = [
        [row for row in range(h) if abs(pixels[col, row] - base) >= 40]
        for col in range(strip.width)
    ]
    start = next((i for i, ink in enumerate(active) if ink), strip.width)
    end = next((i for i in range(start, strip.width) if not active[i]), strip.width)
    width = end - start
    if not (start >= h and 0.35 * h <= width <= h and end + h // 2 < strip.width):
        return False
    heights = []
    for ink in active[start:end]:
        if ink[-1] - ink[0] + 1 != len(ink) or abs(ink[0] + ink[-1] - h) > h / 2:
            return False
        heights.append(len(ink))
    if not (
        0.55 * h <= heights[0] <= h
        and heights[-1] <= heights[0] / 2
        and all(v <= u + 1 for u, v in zip(heights, heights[1:]))
    ):
        return False
    if any(active[end : end + h // 2]):
        return False
    return any(
        all(abs(pixels[col, row] - base) >= 18 for row in range(h))
        for col in range(end + h // 2, min(end + 2 * h, strip.width))
    )


def _zoom_menu_column(image, origin, hit):
    """Recover missing menu peers without allowing a crop to move the target."""
    x, y = origin
    l, t, r, b = hit.rect
    h = b - t
    if not 7 <= h <= 32:
        return False
    left, top = max(0, l - x - 4 * h), max(0, t - y - 8 * h)
    right, bottom = min(image.width, l - x + 20 * h), min(image.height, b - y + 8 * h)
    crop = image.crop((left, top, right, bottom))
    factor = min(4, 2200 // max(crop.size))
    rows, size = _lines(crop.resize((crop.width * factor, crop.height * factor)))
    other = match(rows, hit.text, (x + left, y + top), crop.size, size)
    if (
        not other
        or not other.standalone
        or any(abs(a - b) > 2 for a, b in zip(hit.rect, other.rect))
    ):
        return False
    sx, sy = crop.width / size[0], crop.height / size[1]
    offsets = [
        box.y * sy + top + y - t
        for line in rows
        for _, box in line
        if abs(box.x * sx + left + x - l) <= h / 3
        and 0.7 * h <= box.height * sy <= 1.4 * h
    ]
    return any(
        1.6 * h <= abs(d) <= 3 * h and any(abs(e - 2 * d) < h / 3 for e in offsets)
        for d in offsets
    )


def _menu_item(image, origin, query, lines, scaled, *, retry=True):
    """Distinguish a large leading icon from text in an aligned menu column."""
    count = len(query.split())
    if not count or min(image.size) < 80:
        return None
    terms = query.casefold().split()
    for row in lines:
        if len(row) != count + 1 or [w.casefold() for w, _ in row[1:]] != terms:
            continue
        glyph, icon = row[0]
        word = row[1][1]
        height = max(r.height for _, r in row[1:])
        if (
            len(glyph) != 1
            or not 1.35 * height <= icon.height <= 2.2 * height
            or not 0.8 * icon.height <= icon.width <= 1.2 * icon.height
            or not 0.35 * height <= word.x - icon.x - icon.width <= height
            or abs(icon.y + icon.height / 2 - word.y - word.height / 2) > height / 3
        ):
            continue
        # Look for two more labels on the same text margin at regular
        # vertical intervals, independent of the icon column.
        offsets = [
            box.y - word.y
            for line in lines
            for _, box in line
            if abs(box.x - word.x) <= height / 4
            and 0.7 * height <= box.height <= 1.4 * height
        ]
        if not any(
            1.6 * height <= abs(d) <= 3 * height
            and any(abs(e - 2 * d) < height / 3 for e in offsets)
            for d in offsets
        ):
            if retry:
                hit = match(lines, query, origin, image.size, scaled)
                if _zoom_menu_column(image, origin, hit):
                    return Label(hit.text, hit.rect, True)
                rows, size = _lines(_normalized_labels(image.convert("L")))
                second = _menu_item(image, origin, query, rows, size, retry=False)
                if second and all(
                    abs(a - b) <= 2 for a, b in zip(hit.rect, second.rect)
                ):
                    return Label(hit.text, hit.rect, True)
            continue
        if not match([row[1:]], query, origin, image.size, scaled).standalone:
            continue
        hit = match(lines, query, origin, image.size, scaled)
        l, t, r, b = hit.rect
        zoom = read_small_label(image, origin, (l - 4, t - 4, r + 4, b + 4), query)
        if zoom and all(abs(a - b) <= 2 for a, b in zip(hit.rect, zoom.rect)):
            return Label(hit.text, hit.rect, True)
    return None


def _menu_band(image, origin, hit, groups, index):
    """Check a flat menu bar using gutters and a second, enlarged view of the row."""
    x, y = origin
    l, t, r, b = hit.rect
    height = b - t
    top = t - y - height
    bottom = b - y + 2 * height
    if top < 0 or bottom >= image.height:
        return False
    start = index - 2 if index >= 2 else index - 1
    peers = groups[start : start + 4]
    gaps = [(a[1], b[0]) for a, b in zip(peers, peers[1:])]
    widths = [end - begin for begin, end in gaps]
    if min(widths) < 1.2 * height or max(widths) > 1.25 * min(widths):
        return False
    # Require continuous bar boundaries across all three gutters. A row of
    # uniformly spaced text on a plain page isn't evidence of a menu.
    gray = image.convert("L")
    for begin, end in gaps:
        col = int((begin + end) / 2)
        above, fill, base, below = (
            gray.getpixel((col, row)) for row in (top + 1, t - y - 2, b - y + 1, bottom)
        )
        if abs(fill - base) > 6 or min(abs(above - fill), abs(below - base)) < 9:
            return False
    mid = (l + r) // 2 - x
    left, right = max(0, mid - 30 * height), min(image.width, mid + 30 * height)
    if peers[0][0] < left or peers[-1][1] > right:
        return False
    crop = image.crop((left, top, right, b - y + height))
    factor = min(4, max(1, 2200 // crop.width))
    zoom = crop.resize((crop.width * factor, crop.height * factor))
    rows, size = _lines(zoom)
    other = match(rows, hit.text, (x + left, y + top), crop.size, size)
    if (
        not other
        or not other.standalone
        or any(abs(a - b) > 2 for a, b in zip(hit.rect, other.rect))
    ):
        return False
    # At least two adjacent words must also split independently.
    isolated = [
        (
            left + box.x * crop.width / size[0],
            left + (box.x + box.width) * crop.width / size[0],
        )
        for row in rows
        if len(row) == 1
        for _, box in row
    ]
    return (
        sum(
            any(abs(a - u) <= 2 and abs(b - v) <= 2 for u, v in isolated)
            for a, b in peers
        )
        >= 3
    )


def _tab_strip(image, origin, hit, lines, scaled):
    """Corroborate a merged OCR line only inside a visibly segmented tab strip."""
    x, y = origin
    l, t, r, b = hit.rect
    height = b - t
    if not 8 <= height <= 36 or b - y > min(140, image.height // 4):
        return False
    sx, sy = image.width / scaled[0], image.height / scaled[1]
    words = sorted(
        (box.x * sx, (box.x + box.width) * sx)
        for line in lines
        for _, box in line
        if abs((box.y + box.height / 2) * sy - ((t + b) / 2 - y)) <= height / 3
    )
    if len(words) < 4:
        return False
    groups = []
    for left, right in words:
        if groups and left - groups[-1][1] < height:
            groups[-1] = (groups[-1][0], max(groups[-1][1], right))
        else:
            groups.append((left, right))
    if len(groups) < 4 or any(not 0 <= a < b <= image.width for a, b in groups):
        return False
    # Never split adjacent words within one tab or join across a gutter.
    positions = [
        i
        for i, (left, right) in enumerate(groups)
        if math.floor(left) == l - x and math.ceil(right) == r - x
    ]
    if len(positions) != 1:
        return False
    i = positions[0]
    if i == 0 or i == len(groups) - 1:
        return False
    left_gap = groups[i][0] - groups[i - 1][1]
    right_gap = groups[i + 1][0] - groups[i][1]
    if min(left_gap, right_gap) < 1.2 * height or max(left_gap, right_gap) > 3 * height:
        return False
    gray = image.convert("L")
    # Repeated spacing alone can be a table. Look for a neighboring tab
    # with a distinct fill, or verify the entire menu band independently.
    top, bottom = t - y - 2, b - y + 1
    if top <= height or bottom + height >= gray.height:
        return False

    def tone(pair, row):
        return gray.getpixel((int(sum(pair) / 2), row))

    def raised(pair):
        fill = tone(pair, top)
        return (
            abs(fill - tone(pair, bottom)) <= 6
            and abs(fill - tone(groups[i], top)) >= 12
            and abs(fill - tone(pair, top - height)) >= 12
        )

    if not any(raised(groups[j]) for j in (i - 1, i + 1)):
        return _menu_band(image, origin, hit, groups, i)
    # Independent full-frame segmentation must isolate the exact same text.
    rows, size = _lines(_normalized_labels(gray))
    other = match(rows, hit.text, origin, image.size, size)
    return bool(
        other
        and other.standalone
        and all(abs(a - b) <= 2 for a, b in zip(hit.rect, other.rect))
    )


def _short_receipt(image, origin, query, lines, scaled):
    """Confirm tiny standalone text from a contrast pass and a local zoom."""
    if (
        not lines
        or not 2 <= len(query) <= 7
        or not query.isalpha()
        or max(image.size) > 2200
    ):
        return None
    # The initial pass must already see a separate short label at that
    # position. Never turn part of a sentence into a successful receipt.
    boxes = [
        box
        for row in lines
        for text, box in row
        if abs(len(text) - len(query)) <= 1
        and 6 <= box.height * image.height / scaled[1] <= 16
    ]
    if not boxes:
        return None
    rows, size = _lines(_normalized_labels(image.convert("L")))
    hit = match([row for row in rows if len(row) == 1], query, origin, image.size, size)
    if not hit:
        return None
    l, t, r, b = hit.rect
    sx, sy = image.width / scaled[0], image.height / scaled[1]
    if not any(
        max(
            abs(a - b)
            for a, b in zip(
                hit.rect,
                (
                    origin[0] + box.x * sx,
                    origin[1] + box.y * sy,
                    origin[0] + (box.x + box.width) * sx,
                    origin[1] + (box.y + box.height) * sy,
                ),
            )
        )
        <= 3
        for box in boxes
    ):
        return None
    zoom = read_small_label(image, origin, (l - 4, t - 4, r + 4, b + 4), query)
    if zoom and all(abs(a - b) <= 2 for a, b in zip(hit.rect, zoom.rect)):
        return hit
    return None


def _merged_menu_label(image, origin, hit, lines, scaled):
    """Recognize a conventional English menu bar merged into one OCR row."""
    left, top, right, bottom = hit.rect
    _, y = origin
    height = bottom - top
    if not 8 <= height <= 32 or bottom - y > min(110, image.height // 4):
        return False
    for row in lines:
        words = [word.casefold() for word, _ in row]
        if words[:2] != ["file", "edit"] or "help" not in words:
            continue
        end = words.index("help") + 1
        if end < 4 or hit.text.casefold() not in words[:end]:
            continue
        boxes = [box for _, box in row[:end]]
        sx = image.width / scaled[0]
        gaps = [(a.x + a.width, b.x) for a, b in zip(boxes, boxes[1:])]
        widths = [(b - a) * sx for a, b in gaps]
        if (
            not 0 <= boxes[0].x * sx <= 8 * height
            or (boxes[-1].x + boxes[-1].width) * sx > image.width
            or min(widths) < height
            or max(widths) > 1.5 * min(widths)
        ):
            continue
        # A repeated gap alone could be a line of text. Check the lower
        # boundary in every gutter, then independently magnify the word.
        gray = image.convert("L")
        columns = [int((a + b) * sx / 2) for a, b in gaps]
        if not any(
            all(
                abs(gray.getpixel((c, r)) - gray.getpixel((c, r + 1))) >= 9
                for c in columns
            )
            for r in range(bottom - y, bottom - y + height)
        ):
            continue
        rect = (left - 3, top - 3, right + 3, bottom + 3)
        zoom = read_small_label(image, origin, rect, hit.text)
        return bool(zoom and all(abs(a - b) <= 2 for a, b in zip(hit.rect, zoom.rect)))
    return False


def _menu_root_lines(image, origin, query, lines, scaled):
    """Ignore a longer disclosure caption only for a separately verified menu bar."""
    terms = query.casefold().split()
    if not terms:
        return lines
    kept = []
    for row in lines:
        if (
            len(row) > len(terms) + 1
            and row[0][0] in (">", "›", "▸")
            and [w.casefold() for w, _ in row[1 : 1 + len(terms)]] == terms
        ):
            arrow, first = row[0][1], row[1][1]
            last = row[len(terms)][1]
            extra = row[len(terms) + 1][1]
            if (
                first.y >= scaled[1] / 2
                and 0 < arrow.width <= 0.8 * first.height
                and 0.6 * first.height <= arrow.height <= 1.3 * first.height
                and 0 <= first.x - arrow.x - arrow.width <= first.height
                and 0 <= extra.x - last.x - last.width <= last.height
                and abs(extra.y - last.y) <= last.height / 3
                and sum(w.casefold() == terms[0] for w, _ in row) == 1
            ):
                continue
        kept.append(row)
    if len(kept) == len(lines):
        return lines
    hit = match(kept, query, origin, image.size, scaled)
    if hit and _tab_strip(image, origin, hit, lines, scaled):
        return kept
    return lines


def read_heading(image, origin, query, *, bullet=False):
    """Read a large heading at reduced scale, preserving window coordinates."""
    scale = 800 / max(image.size)
    smaller = image.resize(tuple(max(1, round(d * scale)) for d in image.size))
    lines, size = _lines(smaller)
    if bullet:
        lines = [line[1:] if line and line[0][0] == "•" else line for line in lines]
    hit = match(lines, query, origin, image.size, size)
    return hit if hit and hit.standalone else None


def _split_heading(image, origin, query, lines, scaled):
    """Recheck large labels that Windows split into two aligned OCR lines."""
    terms = query.casefold().split()
    if not 2 <= len(terms) <= 24 or max(scaled) < 1600:
        return None
    prefixes, suffixes = [], []
    for line in lines:
        if not 0 < len(line) < len(terms):
            continue
        words = [word.casefold() for word, _ in line]
        if words == terms[: len(line)]:
            prefixes.append(line)
        if words == terms[-len(line) :]:
            suffixes.append(line)
    if len(prefixes) != 1 or len(suffixes) != 1:
        return None
    left, right = prefixes[0], suffixes[0]
    if len(left) + len(right) != len(terms):
        return None
    a, b = left[-1][1], right[0][1]
    height = min(a.height, b.height)
    if (
        height < 32
        or abs(a.height - b.height) > height / 3
        or abs(a.y + a.height - b.y - b.height) > height / 5
        or not 0 < b.x - a.x - a.width <= height * 0.6
    ):
        return None
    candidate = match([left + right], query, origin, image.size, scaled)
    if not candidate or not candidate.standalone:
        return None
    # _recognize doubles small images. Keep the second pass below 1,600 px
    # and map both sets of boxes directly to the original window.
    hit = read_heading(image, origin, query)
    if not hit:
        return None
    tolerance = max(3, (candidate.rect[3] - candidate.rect[1]) / 5)
    if all(abs(x - y) <= tolerance for x, y in zip(candidate.rect, hit.rect)):
        return hit
    return None


def read(
    image,
    origin,
    query,
    *,
    verify=False,
    whole_line=False,
    presence_only=False,
    menu_root=False,
):
    lines, scaled = _lines(image)
    if menu_root and not (verify or whole_line or presence_only):
        lines = _menu_root_lines(image, origin, query, lines, scaled)
    if verify and not any(lines):
        raise ComputerError("No readable text in the new window image.")
    original = lines
    if whole_line:
        # A heading such as Display may also occur inside its own subtitle.
        # Only a complete line can verify the outcome. Preserve all matches
        # for pointer targeting, where ambiguity must still stop the click.
        count = len(query.split())
        lines = [line for line in lines if len(line) == count]
    if presence_only:
        # A tab may repeat a label in its heading and filter. For a
        # presence check, compare the same occurrence across frames.
        # Never use this result for input or interactive target discovery.
        if not (whole_line and verify):
            raise ValueError("Presence checks require whole-line verification.")
        for line in lines:
            found = match([line], query, origin, image.size, scaled)
            if found and found.standalone:
                return found
        return None
    found = match(lines, query, origin, image.size, scaled)
    if not found and not menu_root:
        found = _split_heading(image, origin, query, original, scaled)
    if whole_line:
        if verify and not found:
            return (
                _dropdown_status(image, origin, query, original, scaled)
                or _menu_item(image, origin, query, original, scaled)
                or _short_receipt(image, origin, query, lines, scaled)
            )
        return found
    if found and _choice_pixels(
        image, origin, Label(found.text, found.rect, True), radio=True
    ):
        for item, _ in radio_labels(image, origin, lines, scaled):
            if item.rect == found.rect and item.text == found.text:
                return item
        return Label(found.text, found.rect, False)
    if found and not found.standalone:
        if not (
            _menu_item(image, origin, query, lines, scaled)
            or _tab_strip(image, origin, found, lines, scaled)
            or (menu_root and _merged_menu_label(image, origin, found, lines, scaled))
        ):
            return found
        found = Label(found.text, found.rect, True)
    gray = image.convert("L")
    if found is None and max(image.size) <= 2200:
        # Retry only an absent label. Never upgrade a substring into a click.
        rows, size = _lines(_normalized_labels(gray))
        found = match(rows, query, origin, image.size, size)
    if found and found.standalone:
        _check_small_labels(gray, origin, found)
    return found


BLANK_WINDOW = "The app window shows only a blank frame. Wait for its content to load before trying again."


def read_small_label(frame, origin, rect, query):
    """Magnify a small region of the same capture. Return only an exact OCR match."""
    from PIL import ImageOps

    left, top, right, bottom = rect
    x, y = origin
    width, height = right - left, bottom - top
    if not (
        0 < width <= 320
        and 0 < height <= 200
        and x <= left
        and y <= top
        and right <= x + frame.width
        and bottom <= y + frame.height
    ):
        return None
    crop = frame.crop((left - x, top - y, right - x, bottom - y))
    high_contrast = ImageOps.autocontrast(crop.convert("L")).convert("RGB")
    scale = 4
    zoom = high_contrast.resize((width * scale, height * scale))
    found = read(zoom, (0, 0), query)
    if not found or not found.standalone:
        return None
    lft, tp, rgt, btm = found.rect
    return Label(
        found.text,
        (
            left + lft // scale,
            top + tp // scale,
            left + math.ceil(rgt / scale),
            top + math.ceil(btm / scale),
        ),
        False,
    )


def blank_content(frame):
    """An Electron client can be solid even though Windows drew caption buttons."""
    w, h = frame.size
    if w < 400 or h < 160:
        return False
    # Ignore the resizable border and the top-right caption buttons only.
    # Keep the rest of the toolbar and the full width of the content area.
    regions = ((10, 8, w - 160, 48), (10, 48, w - 10, h - 10))
    top, body = (frame.crop(rect).getextrema() for rect in regions)
    return top == body and all(low == high for low, high in body)


def capture(hwnd):
    from gaia.computer.providers.windows.windows import WindowProvider

    return WindowProvider().capture_frame(f"window:{hwnd}")
