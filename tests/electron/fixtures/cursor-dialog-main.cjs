// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
"use strict";
const { app, BrowserWindow, nativeImage } = require("electron");
const path = require("node:path");
const PANE = path.resolve(__dirname, "../../../src/gaia/apps/webui/services/browser-pane");
const { TabCdp } = require(path.join(PANE, "cdp-session.cjs"));
const { AgentCursor } = require(path.join(PANE, "cursor.cjs"));
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

// Probe rendered pixels. A cursor under a modal can still report opacity 1.
app.setPath("userData", process.env.USER_DATA);
app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false, width: 560, height: 460 });
  const wc = win.webContents;
  await win.loadURL("about:blank");
  win.showInactive();
  const run = code => wc.executeJavaScript(code);
  await run('document.body.innerHTML = ' + JSON.stringify(
    '<style>dialog, [popover]{box-sizing:border-box;max-width:none;max-height:none;margin:auto;width:96vw;height:94vh;padding:0;border:0;background:white}button{position:absolute;inset:0;margin:auto;width:120px;height:44px;outline:none}</style>' +
    '<dialog id="front"><button id="apply">Apply</button></dialog><div id="menu" popover="manual"><button id="share">Share</button></div>'
  ));
  await run('window.clicks = 0; document.addEventListener("click", e => { if (e.target.id === "apply" && e.isTrusted) window.clicks++ })');
  await run(`{
    const widget = document.createElement("section");
    const shell = widget.attachShadow({ mode: "open" });
    const inner = document.createElement("article");
    shell.appendChild(inner);
    const view = inner.attachShadow({ mode: "open" });
    view.innerHTML = '<dialog style="margin:auto;max-width:none;max-height:none;border:0;padding:0;width:94vw;height:92vh;background:white">' +
      '<button style="position:absolute;inset:0;margin:auto;width:100px;height:40px">Apply</button></dialog>';
    document.body.appendChild(widget);
    window.inside = view.querySelector("dialog");
  }`);
  const cdp = new TabCdp(wc);
  await cdp.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  const capture = async () => {
    const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
    return nativeImage.createFromBuffer(Buffer.from(shot.data, "base64")).toBitmap();
  };
  const x = await run("Math.round(innerWidth/2)");
  const y = await run("Math.round(innerHeight/2)");
  const results = [];
  for (const kind of ["pane", "legacy"]) {
    const cursor = kind === "pane" ? cdp.pointer : new AgentCursor(cdp, { glideMs: 0 });
    const move = async () => {
      if (kind === "pane") await cursor.command("move", x, y, "Click");
      else await cursor.moveTo(x, y, { label: "Click" });
      await wait(200);
    };
    // Start the pointer before the dialog. Opening it must not require a
    // second move to keep the pointer above the page.
    await move();
    await run("front.showModal(); apply.focus()");
    await wait(180);
    const opened = await capture();
    const clean = await cursor.withHidden(capture);
    await move();
    const dialog = await capture();
    const focus = await run("document.activeElement === apply && document.elementFromPoint(" + x + "," + y + ") === apply");
    await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
    const clicked = await cursor.withHidden(capture);
    const unstamped = await cursor.withHidden(async () => {
      await move();
      return capture();
    });
    await wait(200);
    const resumed = await capture();
    await run("front.close(); menu.showPopover(); share.focus()");
    await move();
    const popover = await capture();
    const bareMenu = await cursor.withHidden(capture);
    const intact = await run("menu.matches(':popover-open') && document.activeElement === share");
    await cursor.hide({ immediate: true });
    const afterHide = await capture();
    await run("menu.hidePopover()");
    // A handoff detaches the pane host. Resume on an ordinary page,
    // then repeat with the dialog already open and a new popover above it.
    const plain = await capture();
    await move();
    const returned = await capture();
    await cursor.hide({ immediate: true });
    await run("front.showModal(); apply.focus()");
    const beforeOpenMove = await capture();
    await move();
    const afterOpenMove = await capture();
    await run("menu.showPopover()");
    await wait(160);
    const nested = await capture();
    const nestedBare = await cursor.withHidden(capture);
    await cursor.hide({ immediate: true });
    const released = await capture();
    await run("menu.hidePopover(); front.close()");
    await move();
    await run("inside.showModal()");
    await wait(180);
    const component = await capture();
    const bareComponent = await cursor.withHidden(capture);
    await cursor.hide({ immediate: true });
    await move();
    const componentAgain = await capture();
    await cursor.hide({ immediate: true });
    await run("inside.close()");
    results.push({ kind, opened: !opened.equals(clean), dialog: !dialog.equals(clean),
      component: !component.equals(bareComponent), componentAgain: !componentAgain.equals(bareComponent),
      returned: !returned.equals(plain), initial: !afterOpenMove.equals(beforeOpenMove),
      nested: !nested.equals(nestedBare), released: released.equals(nestedBare),
      clean: clicked.equals(unstamped), resumed: !resumed.equals(clicked), focus,
      popover: !popover.equals(bareMenu), intact, hidden: afterHide.equals(bareMenu) });
    await cursor.dispose();
  }
  console.log("FIXTURE " + JSON.stringify({ results, clicks: await run("window.clicks") }));
  app.exit(0);
}).catch(err => {
  console.error(err);
  app.exit(1);
});
