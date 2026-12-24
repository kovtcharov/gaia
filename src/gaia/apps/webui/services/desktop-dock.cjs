// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
"use strict";

// Keep the same renderer, chat, microphone and cancellation path throughout.
// Use the monitor's work area in DIPs, excluding the taskbar.
function restoredBounds(bounds, area) {
  // On wide monitors Chrome opens on the left. Only move the default
  // centered chat when it fits on the right without resizing it.
  const middle = area.x + area.width / 2;
  if (Math.abs(bounds.x + bounds.width / 2 - middle) > 1 ||
      Math.abs(bounds.y + bounds.height / 2 - area.y - area.height / 2) > 1 ||
      bounds.width + 32 > area.width / 2 || bounds.height > area.height) return bounds;
  return { ...bounds, x: area.x + area.width - bounds.width - 16 };
}

function desktopDock(win, screen, yieldToForeground) {
  const width = 360, height = 128, gap = 16;
  let saved;
  let repaintTimer;
  let repaintOnFocus = false;
  let rounded;
  const axes = ["x", "y", "width", "height"];

  // Windows can round outward at both edges at fractional scale. Reuse the
  // requested rectangle only while that exact readback is unchanged.
  function normalBounds() {
    const bounds = win.getNormalBounds();
    return rounded && axes.every(k => rounded.actual[k] === bounds[k])
      ? rounded.requested : bounds;
  }

  function restoreBounds(requested) {
    win.setBounds(requested);
    const actual = win.getNormalBounds();
    rounded = axes.every(k => Math.abs(actual[k] - requested[k]) <= 2)
      ? { actual, requested } : undefined;
  }

  // Windows can suspend a covered Chromium surface at the previous size.
  // Give both the compact controller and restored chat time to paint,
  // including the 250 ms viewport check in preload. Keep throttling on
  // during long jobs and leave an existing unthrottled preference alone.
  function repaintAfterResize() {
    const contents = win.webContents;
    if (repaintTimer || contents.getBackgroundThrottling()) {
      if (repaintTimer) clearTimeout(repaintTimer);
      else contents.setBackgroundThrottling(false);
      repaintTimer = setTimeout(() => {
        repaintTimer = undefined;
        if (!win.isDestroyed()) contents.setBackgroundThrottling(true);
      }, 650);
    }
    contents.invalidate();
  }

  // Windows can keep a restored chat occluded until the next real input.
  // A queued approval must be visible as soon as the user returns, even
  // after the short resize timer has expired. No polling while away.
  if (yieldToForeground) win.on("focus", () => {
    if (!repaintOnFocus || saved || win.isDestroyed()) return;
    repaintOnFocus = false;
    if (win.isVisible() && !win.isMinimized()) repaintAfterResize();
  });

  function placePanel(x, y) {
    // setPosition can reuse a rounded size and grow the window every time.
    win.setBounds({ x, y, width, height });
    saved.panel = win.getBounds();
  }

  // The Windows worker can ask only the compact panel to move. A point
  // never specifies a destination. Keep Stop on this display and recheck
  // the actual overlap in case the chat was moved or restored in transit.
  if (yieldToForeground) win.hookWindowMessage(0xa741, (tag, point) => {
    if (tag.readUInt32LE(0) !== 0x47414941 || !saved?.panel || win.isDestroyed() ||
        win.isMinimized() || !win.isVisible()) return;
    const target = screen.screenToDipPoint({
      x: point.readInt16LE(0), y: point.readInt16LE(2),
    });
    const bounds = win.getBounds();
    // A manual resize takes precedence over automatic placement.
    if (bounds.width !== saved.panel.width || bounds.height !== saved.panel.height) return;
    const overlaps = (x, y, margin) =>
      target.x >= x - margin && target.x < x + width + margin &&
      target.y >= y - margin && target.y < y + height + margin;
    if (!overlaps(bounds.x, bounds.y, 2)) return;
    const area = screen.getDisplayMatching(bounds).workArea;
    const left = area.x + gap, right = area.x + area.width - width - gap;
    const top = area.y + gap, bottom = area.y + area.height - height - gap;
    if (right < left || bottom < top) return;
    // Prefer the same edge on the opposite end. Short screens may only
    // have room horizontally. Never change the window size or focus.
    const near = Math.abs(bounds.x - left) < Math.abs(bounds.x - right) ? left : right;
    const far = near === left ? right : left;
    for (const [x, y] of [[near, top], [near, bottom], [far, bottom], [far, top]]) {
      if (!overlaps(x, y, gap)) {
        placePanel(x, y);
        return;
      }
    }
  });

  function restore(beside = false, automatic = false) {
    if (!saved || win.isDestroyed()) return;
    const { bounds, minimum, maximized, pinned } = saved;
    saved = undefined;
    if (!pinned) win.setAlwaysOnTop(false);
    win.setMinimumSize(...minimum);
    restoreBounds(beside === true && !maximized && !pinned && !win.isMinimized()
      ? restoredBounds(bounds, screen.getDisplayMatching(bounds).workArea) : bounds);
    if (maximized && !win.isMinimized()) win.maximize();
    // Windows puts a former topmost window ahead of the focused app.
    // Electron can report stale focus after a native click. The backend
    // checks the actual Windows foreground immediately before moving us.
    if (automatic && yieldToForeground && !pinned && !win.isMinimized() &&
        win.isVisible()) {
      repaintOnFocus = true;
      repaintAfterResize();
      yieldToForeground(win.getNativeWindowHandle().readUInt32LE(0));
    }
  }
  win.webContents.on("did-start-navigation", (_event, _url, sameDocument, mainFrame) => {
    if (mainFrame && !sameDocument) restore();
  });
  win.webContents.on("render-process-gone", restore);
  return (active, beside = false, repair = false) => {
    if (repair) {
      if (active || saved || win.isDestroyed() || !win.isVisible() || win.isMinimized() ||
          win.isFullScreen() || win.isMaximized()) return false;
      const bounds = win.getBounds();
      if (bounds.width <= 460 || bounds.height <= 200) return false;
      const normal = normalBounds();
      // Force one native resize notification. Setting the same bounds again
      // is a no-op on Windows, even if the renderer is still dock-sized.
      try {
        win.setBounds({ ...bounds, width: bounds.width + 1 });
      } finally {
        restoreBounds(normal);
      }
      return false;
    }
    if (!active) { restore(beside, true); return false; }
    if (saved) return true;
    if (!win.isVisible() || win.isMinimized() || win.isFullScreen()) return false;
    const area = screen.getDisplayMatching(win.getBounds()).workArea;
    if (area.width < width + 2 * gap || area.height < height + 2 * gap) return false;
    repaintOnFocus = false;
    saved = { bounds: normalBounds(), minimum: win.getMinimumSize(),
      maximized: win.isMaximized(), pinned: win.isAlwaysOnTop() };
    try {
      if (saved.maximized) win.unmaximize();
      win.setMinimumSize(width, height);
      placePanel(area.x + area.width - width - gap, area.y + area.height - height - gap);
      // Electron's default Windows level puts the window behind the taskbar.
      // When the taskbar loses topmost status, ordinary apps can then cover
      // Stop. The popup level avoids that reorder. Stay inside the work area.
      if (!saved.pinned) {
        if (yieldToForeground) win.setAlwaysOnTop(true, "pop-up-menu");
        else win.setAlwaysOnTop(true);
      }
      if (yieldToForeground) repaintAfterResize();
      return true;
    } catch (err) {
      restore();
      throw err;
    }
  };
}
module.exports = { desktopDock };
