// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
"use strict";
const { app, BrowserWindow, session } = require("electron");
const assert = require("node:assert/strict");
const path = require("path");
const PANE = path.join(__dirname, "..", "..", "..", "src", "gaia", "apps", "webui", "services", "browser-pane");
const { PaneHost, PANE_PARTITION } = require(path.join(PANE, "pane-host.cjs"));
// Run the production tab host in its own profile. Chromium serves the page
// from the session handler without listening on a network interface.
app.setPath("userData", process.env.USER_DATA);
app.whenReady().then(async () => {
  const win = new BrowserWindow({ show: false, width: 520, height: 440 });
  win.showInactive();
  const ses = session.fromPartition(PANE_PARTITION);
  const site = "https://cursor.example";
  ses.protocol.handle("https", () => new Response(
    `<!doctype html><title>Audit</title><style>body{margin:25px}select,input{display:block;width:160px;height:32px;margin-bottom:14px}</style>
    <form id="a"><select id="source" data-gaia-ref="g1e1"><option>One</option><option>Two</option></select>
    <select id="next" data-gaia-ref="g1e2"><option>Blue</option><option>Red</option></select></form>
    <form id="b"><select data-gaia-ref="g1e3"><option>Short</option><option>Long</option></select></form>
    <div id="cover"></div><script>window.edits=[];document.addEventListener('change',e=>edits.push(e.target.id));</script>`,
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
  const query = js => wc.executeJavaScript(js);
  const point = cdp.pointer;
  const command = point.command.bind(point);
  let onPrepare, moves;
  point.command = async (action, ...args) => {
    const result = await command(action, ...args);
    if (action === "move") moves.push(result);
    if (action === "prepare" && onPrepare) await onPrepare();
    return result;
  };
  // Ask Chromium for normal motion independent of the test machine's settings.
  const media = value => cdp.send("Emulation.setEmulatedMedia", {
    features: [{ name: "prefers-reduced-motion", value }],
  });
  await media("no-preference");
  const edit = async (ref, text, nextFieldRef) => {
    const action = { kind: "fill", text, pressEnter: false, nextFieldRef };
    const target = { frameId: null, selector: '[data-gaia-ref="' + ref + '"]' };
    const reply = await host.agentAct(chat, id, action, target, [site]);
    assert.equal(reply.dialog, undefined);
  };
  const start = async (nextRef, hook) => {
    moves = [];
    onPrepare = hook;
    await query('source.selectedIndex=0;next.selectedIndex=0;next.disabled=false;next.style.cssText="";cover.style.cssText="";edits=[]');
    await edit("g1e1", "Two", nextRef);
    onPrepare = null;
    // Starting a visual cue alone cannot make an edit.
    assert.deepEqual(await query("edits"), ["source"]);
    assert.equal(await query("next.value"), "Blue");
  };
  const finish = async () => {
    await edit("g1e2", "Red");
    assert.deepEqual(await query("edits"), ["source", "next"]);
    assert.equal(await query("next.value"), "Red");
    assert.equal(moves.length, 2, "both actions re-locate their target");
    return moves[1];
  };
  const observe = () => host.agentEvaluate(chat, id, "() => document.title", {}, "main", [site]);
  const listeners = () => win.listenerCount("hide") + win.listenerCount("minimize");
  const before = listeners();
  await start();
  const uncued = await finish();
  assert.ok(uncued > 0);
  let prepared = 0;
  await start("g1e2", () => { prepared++; });
  assert.equal(prepared, 1);
  // Compare the renderer's remaining motion budget for the same trip.
  // Avoid a wall-clock threshold that depends on Chromium startup or load.
  assert.ok(await finish() < uncued, "the valid cue must advance the glide");
  await start("g1e2");
  await query("next.style.marginLeft='84px'");
  assert.ok(await finish() > 0, "a layout shift needs a new glide");
  for (const [ref, change] of [
    ["g1e2", "next.disabled=true"],
    ["g1e2", "next.style.opacity='0'"],
    ["g1e2", "cover.style.cssText='position:fixed;inset:0;background:black'"],
    ["g1e2", "next.replaceWith(next.cloneNode(true))"],
    ["g1e3", "true"],
  ]) {
    await start(ref, () => query(change));
    await query('next.disabled=false;next.style.cssText="";cover.style.cssText=""');
    assert.ok(await finish() > 0, "an invalid cue must not be reused");
  }
  await observe();
  for (const input of [
    { type: "mouseDown", x: 411, y: 213 },
    { type: "mouseMove", x: 412, y: 212, movementX: 3 },
    { type: "keyDown", key: "a", code: "KeyA" },
  ]) {
    await start("g1e2", () => {
      assert.equal(tab.dispatching, true);
      assert.equal(point.visible, true);
      wc.emit("input-event", {}, input);
    });
    assert.equal((await observe()).userInteracted, true);
    assert.equal(point.visible, false);
    host.setControl(id, "user");
    host.setControl(id, "shared");
  }
  // Interrupt between Chromium's real hover and the following mouse press.
  // Inject at the host boundary so this also works in an unfocused test window.
  await query("document.body.insertAdjacentHTML('beforeend','<input id=note data-gaia-ref=g1e4 value=Original>'); window.hits=0; note.onclick=()=>window.hits++; true");
  const send = cdp.send.bind(cdp);
  for (const phase of ["mouseMoved", "mouseReleased"]) {
    cdp.send = async (method, params, ...rest) => {
      const result = await send(method, params, ...rest);
      if (method === "Input.dispatchMouseEvent" && params.type === phase) {
        wc.emit("input-event", {}, { type: "mouseMove", x: 315, y: 190, movementX: 64 });
      }
      return result;
    };
    await assert.rejects(edit("g1e4", "Changed"), { code: "user_active" });
    assert.equal(await query("window.hits"), phase === "mouseMoved" ? 0 : 1);
    assert.equal(await query("note.value"), "Original");
    assert.equal(await query("Object.getOwnPropertyNames(window).some(k => k.startsWith('__gaiaPress'))"), false);
    assert.equal((await observe()).userInteracted, true);
    assert.equal(point.visible, false);
    host.setControl(id, "shared");
  }
  cdp.send = send;
  await edit("g1e4", "After handoff");
  assert.equal(await query("note.value"), "After handoff");
  assert.equal(await query("window.hits"), 2);
  await media("reduce");
  await start("g1e2");
  assert.equal(await finish(), 0);
  await start("g1e2", () => win.hide());
  assert.equal(point.visible, false);
  assert.equal(listeners(), before);
  host.dispose();
  console.log("FIXTURE", JSON.stringify({ prepared, handoff: true, retired: true }));
  app.exit(0);
}).catch(err => {
  console.error(err);
  app.exit(1);
});
