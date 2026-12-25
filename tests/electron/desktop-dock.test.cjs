// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
const { EventEmitter } = require("events");
const fs = require("node:fs");
const vm = require("node:vm");
const { desktopDock } = require("../../src/gaia/apps/webui/services/desktop-dock.cjs");

test.each(["stale", "restored", "redocked"])("preload checks the viewport once after restore (%s)", async state => {
  const invoke = jest.fn().mockResolvedValue(false);
  const viewport = { innerWidth: 360, innerHeight: 128 };
  const later = jest.fn();
  const contextBridge = { exposeInMainWorld: (key, value) => { viewport[key] = value; } };
  const source = fs.readFileSync(require.resolve("../../src/gaia/apps/webui/preload.cjs"), "utf8");
  vm.runInNewContext(source, {
    require: () => ({ contextBridge, ipcRenderer: { invoke } }),
    process: { platform: "win32" }, window: viewport, setTimeout: later,
  });
  const dock = viewport.gaiaAPI.computerUse.dock;
  await dock(true);
  expect(invoke).toHaveBeenCalledWith("computer-use:dock", true, undefined);
  await dock(false, true);
  expect(invoke).toHaveBeenCalledWith("computer-use:dock", false, true);
  if (state === "restored") Object.assign(viewport, { innerWidth: 1400, innerHeight: 900 });
  if (state === "redocked") await dock(true);
  expect(later).toHaveBeenCalledTimes(1);
  invoke.mockClear();
  later.mock.calls[0][0]();
  if (state === "stale") expect(invoke).toHaveBeenCalledWith("computer-use:dock", false, false, true);
  else expect(invoke).not.toHaveBeenCalled();
});

function fixture() {
  const normal = { x: -1234, y: 129, width: 920, height: 620 };
  const win = Object.assign(new EventEmitter(), {
    webContents: Object.assign(new EventEmitter(), {
      getBackgroundThrottling: jest.fn(() => true),
      setBackgroundThrottling: jest.fn(),
      invalidate: jest.fn(),
    }), getNormalBounds: () => normal, getBounds: () => normal,
    isDestroyed: () => false, isVisible: () => true, isMinimized: () => false,
    isMaximized: () => true, isFullScreen: () => false, isAlwaysOnTop: () => false,
    getMinimumSize: () => [800, 520], setMinimumSize: jest.fn(), setBounds: jest.fn(),
    setAlwaysOnTop: jest.fn(), maximize: jest.fn(), unmaximize: jest.fn(),
    hookWindowMessage: jest.fn(),
  });
  const workArea = { x: -1440, y: 40, width: 1440, height: 860 };
  return { win, normal, dock: desktopDock(win, { getDisplayMatching: () => ({ workArea }) }) };
}

test("docks once on the same monitor above the taskbar and restores the normal and maximized layout", () => {
  const { win, normal, dock } = fixture();
  expect(dock(true)).toBe(true);
  dock(true);
  expect(win.unmaximize).toHaveBeenCalledTimes(1);
  expect(win.setBounds).toHaveBeenCalledWith({ x: -376, y: 756, width: 360, height: 128 });
  dock(false);
  dock(false);
  expect(win.setMinimumSize).toHaveBeenLastCalledWith(800, 520);
  expect(win.setBounds).toHaveBeenLastCalledWith(normal);
  expect(win.setAlwaysOnTop).toHaveBeenLastCalledWith(false);
  expect(win.maximize).toHaveBeenCalledTimes(1);
});

test("a renderer crash restores the window", () => {
  const { win, normal, dock } = fixture();
  dock(true);
  win.webContents.emit("render-process-gone");
  expect(win.setBounds).toHaveBeenLastCalledWith(normal);
});

test("a stale compact renderer gets a resize without changing the final window bounds", () => {
  const { win, normal, dock } = fixture();
  win.isMaximized = () => false;
  dock(true);
  dock(false);
  win.setBounds.mockClear();
  dock(false, false, true);
  expect(win.setBounds.mock.calls).toEqual([[{ ...normal, width: normal.width + 1 }], [normal]]);
  dock(true);
  win.setBounds.mockClear();
  dock(false, false, true);
  expect(win.setBounds).not.toHaveBeenCalled();
});

test.each(["isFullScreen", "isMinimized", "isMaximized", "isDestroyed"])("a late resize respects %s", method => {
  const { win, dock } = fixture();
  win.isMaximized = () => false;
  win[method] = () => true;
  dock(false, false, true);
  expect(win.setBounds).not.toHaveBeenCalled();
});

test.each(["isFullScreen", "isMinimized"])("respects %s", (method) => {
  const { win, dock } = fixture();
  win[method] = () => true;
  expect(dock(true)).toBe(false);
  expect(win.setBounds).not.toHaveBeenCalled();
});

test("keeps a completed search visible beside the default chat on a wide monitor", () => {
  const { win, normal } = fixture();
  const area = { x: -3440, y: 0, width: 3440, height: 1392 };
  Object.assign(normal, { x: -2420, y: 246, width: 1400, height: 900 });
  win.isMaximized = () => false;
  const dock = desktopDock(win, { getDisplayMatching: () => ({ workArea: area }) });
  dock(true);
  dock(false, true);
  expect(win.setBounds).toHaveBeenLastCalledWith({ ...normal, x: -1416 });
  dock(true);
  dock(false);
  expect(win.setBounds).toHaveBeenLastCalledWith(normal);
  normal.x += 40;
  dock(true);
  dock(false, true);
  expect(win.setBounds).toHaveBeenLastCalledWith(normal);
});

test("restores the original size and position when the chat cannot fit alongside", () => {
  const { win, normal, dock } = fixture();
  win.isMaximized = () => false;
  Object.assign(normal, { x: -1180, y: 160 });
  dock(true);
  dock(false, true);
  expect(win.setBounds).toHaveBeenLastCalledWith(normal);
});

test.each(["automatic", "focused", "hidden", "minimized", "pinned", "crash", "navigation"])(
  "automatic restore defers foreground verification to Windows (%s)", mode => {
    const { win, normal } = fixture();
    const lower = jest.fn();
    const area = { x: -1440, y: 40, width: 1440, height: 860 };
    const dock = desktopDock(win, { getDisplayMatching: () => ({ workArea: area }) }, lower);
    win.isMaximized = () => false;
    win.isAlwaysOnTop = () => mode === "pinned";
    win.isFocused = () => mode === "focused";
    win.getNativeWindowHandle = () => Buffer.from([0x78, 0x56, 0x34, 0x12, 0, 0, 0, 0]);
    expect(dock(true)).toBe(true);
    win.isVisible = () => mode !== "hidden";
    win.isMinimized = () => mode === "minimized";
    if (mode === "crash") win.webContents.emit("render-process-gone");
    if (mode === "navigation") win.webContents.emit("did-start-navigation", {}, "", false, true);
    dock(false);
    dock(false);
    expect(win.setBounds).toHaveBeenLastCalledWith(normal);
    if (mode === "automatic" || mode === "focused") {
      expect(lower).toHaveBeenCalledTimes(1);
      expect(lower).toHaveBeenCalledWith(0x12345678);
    } else {
      expect(lower).not.toHaveBeenCalled();
    }
  }
);

describe("Windows chat repaint after yielding to the target", () => {
  beforeEach(() => { jest.useFakeTimers(); });
  afterEach(() => { jest.useRealTimers(); });

  function windows() {
    const { win } = fixture();
    win.isMaximized = () => false;
    win.getNativeWindowHandle = () => Buffer.alloc(8);
    const lower = jest.fn();
    const area = { x: 0, y: 0, width: 1920, height: 1080 };
    const dock = desktopDock(win, { getDisplayMatching: () => ({ workArea: area }) }, lower);
    return { win, contents: win.webContents, dock, lower };
  }

  test("keeps Stop above ordinary windows inside the work area without stealing focus", () => {
    const { win, dock } = windows();
    win.focus = jest.fn();
    dock(true);
    expect(win.setBounds).toHaveBeenCalledWith({ x: 1544, y: 936, width: 360, height: 128 });
    expect(win.setAlwaysOnTop).toHaveBeenCalledWith(true, "pop-up-menu");
    expect(win.focus).not.toHaveBeenCalled();
    dock(false);
    expect(win.setAlwaysOnTop).toHaveBeenLastCalledWith(false);
    expect(win.focus).not.toHaveBeenCalled();
  });

  test("leaves a previously pinned window at its original level", () => {
    const { win, dock } = windows();
    win.isAlwaysOnTop = () => true;
    dock(true);
    dock(false);
    expect(win.setAlwaysOnTop).not.toHaveBeenCalled();
  });

  test("repaints once on returning to a covered chat after the resize timer has ended", () => {
    const { win, contents, dock } = windows();
    win.emit("focus");
    expect(contents.invalidate).not.toHaveBeenCalled();
    dock(true);
    dock(false);
    jest.advanceTimersByTime(1000);
    contents.invalidate.mockClear();
    contents.setBackgroundThrottling.mockClear();
    win.emit("focus");
    win.emit("focus");
    expect(contents.invalidate).toHaveBeenCalledTimes(1);
    jest.advanceTimersByTime(1000);
    expect(contents.setBackgroundThrottling.mock.calls).toEqual([[false], [true]]);
    expect(jest.getTimerCount()).toBe(0);
  });

  test("a second desktop task cancels the earlier focus repaint", () => {
    const { win, contents, dock } = windows();
    dock(true);
    dock(false);
    dock(true);
    jest.advanceTimersByTime(1000);
    contents.invalidate.mockClear();
    win.emit("focus");
    expect(contents.invalidate).not.toHaveBeenCalled();
    expect(jest.getTimerCount()).toBe(0);
  });

  test("repaints the chat even if Windows covers the renderer before its next frame", () => {
    const { dock, contents, lower } = windows();
    dock(true);
    expect(contents.setBackgroundThrottling).toHaveBeenCalledWith(false);
    expect(contents.invalidate).toHaveBeenCalledTimes(1);
    dock(false);
    expect(contents.setBackgroundThrottling).toHaveBeenCalledWith(false);
    expect(contents.setBackgroundThrottling.mock.invocationCallOrder[0])
      .toBeLessThan(lower.mock.invocationCallOrder[0]);
    expect(contents.invalidate).toHaveBeenCalledTimes(2);
    jest.advanceTimersByTime(1000);
    expect(contents.setBackgroundThrottling.mock.calls).toEqual([[false], [true]]);
    expect(jest.getTimerCount()).toBe(0);
  });

  test("two close finishes share one bounded repaint window", () => {
    const { dock, contents } = windows();
    dock(true);
    dock(false);
    jest.advanceTimersByTime(400);
    dock(true);
    dock(false);
    jest.advanceTimersByTime(400);
    expect(contents.setBackgroundThrottling).not.toHaveBeenCalledWith(true);
    expect(contents.invalidate).toHaveBeenCalledTimes(4);
    jest.advanceTimersByTime(1000);
    expect(contents.setBackgroundThrottling.mock.calls).toEqual([[false], [true]]);
  });

  test.each(["disabled", "gone", "minimized", "hidden"])("respects an already %s window", mode => {
    const { win, contents, dock } = windows();
    if (mode === "disabled") contents.getBackgroundThrottling.mockReturnValue(false);
    dock(true);
    jest.advanceTimersByTime(1000);
    if (mode === "disabled") expect(contents.setBackgroundThrottling).not.toHaveBeenCalled();
    contents.setBackgroundThrottling.mockClear();
    if (mode === "minimized") win.isMinimized = () => true;
    if (mode === "hidden") win.isVisible = () => false;
    if (mode === "gone") win.isDestroyed = () => true;
    dock(false);
    jest.advanceTimersByTime(1000);
    expect(contents.setBackgroundThrottling).not.toHaveBeenCalled();
  });

  test("the compact controller can paint immediately without staying awake for the whole job", () => {
    const { contents, dock } = windows();
    dock(true);
    expect(contents.invalidate).toHaveBeenCalledTimes(1);
    jest.advanceTimersByTime(1000);
    expect(contents.setBackgroundThrottling.mock.calls).toEqual([[false], [true]]);
    dock(false);
    jest.advanceTimersByTime(1000);
    expect(contents.setBackgroundThrottling.mock.calls).toEqual([[false], [true], [false], [true]]);
    expect(jest.getTimerCount()).toBe(0);
  });

  test("a close during repaint leaves no work for a destroyed window", () => {
    const { win, contents, dock } = windows();
    dock(true);
    dock(false);
    win.isDestroyed = () => true;
    jest.advanceTimersByTime(1000);
    expect(contents.setBackgroundThrottling.mock.calls).toEqual([[false]]);
    expect(jest.getTimerCount()).toBe(0);
  });
});

test.each([1, 2])("rounding by %i DIP never accumulates over 50 turns or undoes a manual change", drift => {
  const { win, normal, dock } = fixture();
  let actual = { ...normal };
  win.isMaximized = () => false;
  win.getNormalBounds = () => ({ ...actual });
  win.setBounds.mockImplementation(bounds => {
    actual = { ...bounds, x: bounds.x - 1, width: bounds.width + drift, height: bounds.height + drift };
  });
  for (let i = 0; i < 50; i++) {
    dock(true);
    dock(false);
    expect(win.setBounds).toHaveBeenLastCalledWith(normal);
  }
  actual = { ...actual, width: 1077, x: -1392 };
  const manual = { ...actual };
  dock(true);
  dock(false);
  expect(win.setBounds).toHaveBeenLastCalledWith(manual);
  dock(true);
  dock(false);
  expect(win.setBounds).toHaveBeenLastCalledWith(manual);
});

test("keeps a larger OS correction instead of reapplying out-of-bounds coordinates", () => {
  const { win, normal, dock } = fixture();
  let actual = { ...normal };
  win.isMaximized = () => false;
  win.getNormalBounds = () => ({ ...actual });
  win.setBounds.mockImplementation(bounds => {
    actual = { ...bounds, x: Math.max(0, bounds.x) };
  });
  dock(true);
  dock(false);
  dock(true);
  dock(false);
  expect(win.setBounds).toHaveBeenLastCalledWith({ ...normal, x: 0 });
});

describe("the compact Windows controller moves out of the target's way", () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  function setup(area = { x: -1440, y: -900, width: 1440, height: 860 }) {
    const { win, normal } = fixture();
    const screen = {
      getDisplayMatching: () => ({ workArea: area }),
      screenToDipPoint: jest.fn(({ x, y }) => ({ x: x / 1.5, y: y / 1.5 })),
    };
    let bounds = { ...normal };
    win.isMaximized = () => false;
    win.getNativeWindowHandle = () => Buffer.alloc(8);
    win.getBounds = () => bounds;
    win.setBounds = jest.fn(next => { bounds = next; });
    const dock = desktopDock(win, screen, jest.fn());
    const send = (x, y, tag = 0x47414941) => {
      const w = Buffer.alloc(8), l = Buffer.alloc(8);
      w.writeUInt32LE(tag);
      l.writeInt16LE(x * 1.5, 0);
      l.writeInt16LE(y * 1.5, 2);
      const hook = win.hookWindowMessage.mock.calls.find(([id]) => id === 0xa741);
      if (hook) hook[1](w, l);
    };
    return { win, screen, normal, dock, send };
  }

  test("a topmost Stop window uncovers a button without focus or restoring the entire chat", () => {
    const { win, normal, dock, send, screen } = setup();
    expect(dock(true)).toBe(true);
    expect(win.getBounds()).toEqual({ x: -376, y: -184, width: 360, height: 128 });
    send(-120, -100);
    expect(screen.screenToDipPoint).toHaveBeenCalledWith({ x: -180, y: -150 });
    expect(win.getBounds()).toEqual({ x: -376, y: -884, width: 360, height: 128 });
    expect(win.setAlwaysOnTop).toHaveBeenCalledTimes(1);
    send(-120, -100);
    expect(win.setBounds).toHaveBeenCalledTimes(2);
    send(-120, -800);
    expect(win.getBounds().y).toBe(-184);
    dock(false);
    expect(win.getBounds()).toEqual(normal);
    expect(win.setAlwaysOnTop).toHaveBeenLastCalledWith(false);
  });

  test.each([1, 2])("rounding by %i DIP never grows the panel across repeated moves", drift => {
    const { win, dock, send } = setup();
    const resize = win.setBounds.getMockImplementation();
    win.setBounds.mockImplementation(b => resize({ ...b, width: b.width + drift, height: b.height + drift }));
    // Electron implements setPosition with a read of the rounded bounds.
    win.setPosition = (x, y) => win.setBounds({ ...win.getBounds(), x, y });
    dock(true);
    for (let i = 0; i < 12; i++) {
      send(-120, i % 2 ? -800 : -100);
      expect(win.getBounds()).toEqual({
        x: -376, y: i % 2 ? -184 : -884, width: 360 + drift, height: 128 + drift,
      });
    }
  });

  test("on a short display the panel can move sideways instead", () => {
    const { win, dock, send } = setup({ x: 0, y: 0, width: 900, height: 200 });
    dock(true);
    send(820, 110);
    expect(win.getBounds()).toEqual({ x: 16, y: 56, width: 360, height: 128 });
  });

  test("no safe corner means no move, even at the minimum work area", () => {
    const { win, dock, send } = setup({ x: 0, y: 0, width: 392, height: 160 });
    dock(true);
    send(100, 100);
    expect(win.setBounds).toHaveBeenCalledTimes(1);
  });

  test.each(["restored", "hidden", "minimized", "outside", "wrong tag", "closing", "resized"])(
    "ignore a message when %s", state => {
      const { win, dock, send } = setup();
      dock(true);
      if (state === "restored") dock(false);
      if (state === "hidden") win.isVisible = () => false;
      if (state === "minimized") win.isMinimized = () => true;
      if (state === "closing") win.isDestroyed = () => true;
      if (state === "resized") win.setBounds({ ...win.getBounds(), height: 185 });
      win.setBounds.mockClear();
      send(state === "outside" ? -800 : -120, -100, state === "wrong tag" ? 123 : undefined);
      expect(win.setBounds).not.toHaveBeenCalled();
    },
  );
});
