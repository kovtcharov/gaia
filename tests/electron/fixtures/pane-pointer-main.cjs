// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
"use strict";
const { app, BrowserWindow, session, nativeImage } = require("electron");
const path = require("path");
const PANE = path.join(__dirname, "..", "..", "..", "src", "gaia", "apps", "webui", "services", "browser-pane");
const { PaneHost, PANE_PARTITION } = require(path.join(PANE, "pane-host.cjs"));
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
// Run the production tab host in its own profile. Chromium serves the page
// from the session handler without listening on a network interface.
app.setPath("userData", process.env.USER_DATA);
app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false, width: 520, height: 440 });
  win.showInactive();
  const ses = session.fromPartition(PANE_PARTITION);
  const site = "https://cursor.example";
  ses.protocol.handle("https", () => new Response(
    '<!doctype html><title>Audit</title><style>body{margin:40px;font:17px sans-serif;color:#253a50}button{padding:14px 38px;font:18px sans-serif;background-color:#ebf5ff;border:1px solid #3781bf;border-radius:8px;outline:none}</style>' +
    '<h2>Dispatch review</h2><p>Pending invoices · 14 records</p>' +
    '<button id="search">Search</button><script>window.requests=0; document.querySelector("button").onclick = e=>{if(e.isTrusted)window.requests++};</script>',
    { headers: { "Content-Type": "text/html; charset=utf-8" } }
  ));
  const noop = () => {};
  const host = new PaneHost({
    window: win, session: ses, publish: noop, blockedPorts: () => [],
    recentStore: { load: () => new Map(), save: noop }, goneChats: new Set(),
    onToggleRequest: noop, onShowRequest: noop, openExternal: noop,
  });
  const chat = "audit";
  host.setView(chat, true);
  host.setBounds({ x: 0, y: 0, width: 500, height: 400 });
  await host.agentOpen(chat, site + "/queue", [site]);
  const id = host.activeTabId;
  const tab = host.tabs.get(id);
  const cdp = tab.cdp;
  const wc = tab.view.webContents;
  const target = { frameId: null, selector: "#search" };
  const click = () => host.agentAct(chat, id, { kind: "click" }, target, [site]);
  const raw = async () => Buffer.from((await cdp.send("Page.captureScreenshot", { format: "png" })).data,"base64");
  const shot = async () => Buffer.from((await host.agentScreenshot(chat, id, null, 2000, [site])).png, "base64");
  const same = (a, b) => nativeImage.createFromBuffer(a).toBitmap().equals(nativeImage.createFromBuffer(b).toBitmap());
  const clean = await shot();
  await click();
  const immediate = await shot();
  // Let both the pulse and the old short timeout pass. A clean screenshot
  // must be identical to the page without the overlay, including the target.
  await wait(1550);
  const linger = await raw();
  const second = await shot();
  const resumed = await raw();
  host.setControl(id, "user");
  const stopped = await raw();
  host.setControl(id, "shared");
  await cdp.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  await click();
  const reduced = await raw();
  // A started navigation can turn into a download and never replace the page.
  cdp.onNavigationStarted();
  const aborted = await shot();
  const retired = await raw();
  await click();
  // No sign-in site is opened. A cancelled redirect leaves this fixture in place.
  cdp.suspendForAuth();
  await wait(200);
  cdp.resumeAfterAuth();
  await cdp.ready;
  const cancelled = await raw();
  const trusted = await wc.executeJavaScript("window.requests");
  console.log("FIXTURE " + JSON.stringify({
    pane: !tab.cursor && !!cdp.pointer,
    clean: same(immediate, clean) && same(second, clean),
    visible: !same(linger, clean) && same(resumed, linger),
    stopped: same(stopped, clean),
    reduced: !same(reduced, clean),
    retired: same(aborted, clean) && same(retired, clean),
    cancelled: same(cancelled, clean),
    trusted,
  }));
  host.dispose();
  app.exit(0);
}).catch(err => {
  console.error(err);
  app.exit(1);
});
