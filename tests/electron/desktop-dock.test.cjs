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
  const win = {
    webContents: new EventEmitter(), getNormalBounds: () => normal, getBounds: () => normal,
    isDestroyed: () => false, isVisible: () => true, isMinimized: () => false,
    isMaximized: () => true, isFullScreen: () => false, isAlwaysOnTop: () => false,
    getMinimumSize: () => [800, 520], setMinimumSize: jest.fn(), setBounds: jest.fn(),
    setAlwaysOnTop: jest.fn(), maximize: jest.fn(), unmaximize: jest.fn(),
  };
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
