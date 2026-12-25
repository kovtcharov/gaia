// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
"use strict";

const { app, BrowserWindow } = require("electron");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

app.setPath("userData", process.env.USER_DATA);
app.whenReady().then(async () => {
  const source = fs.readFileSync(path.join(__dirname, "../../../cpp/src/browser_pane.cpp"), "utf8");
  const match = /kSnapshotJs = R"JS\(([\s\S]+?)\)JS";/.exec(source);
  assert.ok(match, "the native browser snapshot script is available");
  // Join adjacent C++ raw literals, just as the native compiler does.
  const snapshotJs = match[1].replace(/\)JS"\s+R"JS\(/g, "");
  const win = new BrowserWindow({ show: false, width: 820, height: 600 });
  const run = script => win.webContents.executeJavaScript(script);
  const findScript = /kFindJs = R"JS\(([\s\S]+?)\)JS";/.exec(source);
  assert.ok(findScript, "the native page search script is available");
  const find = term => run(`(${findScript[1]})([${JSON.stringify(term)}, 60])`);
  await win.loadURL("about:blank");
  await run(`document.body.innerHTML = \`
    <label>Region<select id="region"><option>Any</option>
      <option value="NE" label="North East" selected>RawCode</option></select></label>
    <label for="topic">Topic</label><select id="topic"></select>
    <select aria-label="Languages" multiple>
      <option selected>Chinese</option><option>French</option><option selected>Hindi</option>
    </select>
    <div role="status">32 results</div>
    <div role="status" hidden>NOT VISIBLE</div>
    <table><tr><td>45</td><td>Gray fox</td></tr><tr><td>14</td><td>Blue jay</td></tr></table>
    <textarea>Original notes</textarea>
    <input aria-label="Query" type="text" value="Original query">
    <input aria-label="Empty search" type="search">
    <input aria-label="Blank" type="text">
    <input aria-label="Locked" type="text" readonly>
    <input aria-label="Spaces" type="text" value=" ">
    <input aria-label="Private" autocomplete="current-password" type="text">
    <input type="password" value="NEVER SHOW">
    <input type="password" role="textbox" value="NEVER SHOW" aria-label="Log in">
    <input type="text" autocomplete="current-password" value="NEVER SHOW">
    <input type="submit" value="Continue">
    <button>Apply</button>
    <div id="long"></div>
    <dialog><h2>Record 45</h2><dl><dt>Habitat</dt><dd>Forest</dd></dl><button>Close</button></dialog>\`;
    const topic = document.getElementById('topic');
    for (let i = 1; i <= 150; ++i) topic.add(new Option("Choice " + i, String(i)));
    topic.selectedIndex = 149;
    document.getElementById('long').textContent = 'Long text '.repeat(800);
    true;`);
  const snapshot = gen => run(`(${snapshotJs})({ attr: "data-test-ref", gen: ${gen}, maxNameChars: 120, maxElements: 120, maxTextChars: 4000 })`);
  const page = await snapshot(1);
  const [region, topic, languages] = page.elements.filter(el => el.role === "select");
  assert.equal(region.name, "Region");
  assert.equal(region.value, "North East");
  assert.match(region.options, /Any/);
  assert.equal(topic.name, "Topic");
  assert.equal(topic.value, "Choice 150");
  assert.ok(topic.options.length <= 240 && !topic.options.includes("Choice 99"));
  assert.equal(languages.value, "Chinese, Hindi");
  assert.ok(page.text_truncated && page.text.length <= 4000);
  assert.match(page.text, /45 \| Gray fox\n14 \| Blue jay/);
  assert.doesNotMatch(JSON.stringify(page), /NOT VISIBLE|NEVER SHOW/);
  assert.equal(page.elements.filter(el => el.role === "password").length, 4);
  assert.deepEqual(page.elements.filter(el => el.empty).map(el => el.name), ["Empty search", "Blank"]);
  assert.equal(page.elements.find(el => el.name === "Empty search").role, "searchbox");
  assert.equal(page.elements.find(el => el.name === "Blank").role, "textbox");
  assert.ok(page.elements.filter(el => el.role === "password").every(el => !el.namedControl));
  assert.equal(page.elements.find(el => el.name === "Original notes").namedControl, undefined);
  assert.equal(page.elements.find(el => el.name === "Query").namedControl, true);
  assert.equal(region.namedControl, true);
  assert.ok(page.elements.some(el => el.name === "Continue"));
  assert.equal(page.statusText, "32 results");
  await run('document.getElementById("region").selectedIndex = 0; document.querySelector("dialog").showModal()');
  const detail = await snapshot(2);
  assert.equal(detail.modal, true);
  assert.equal(detail.dialogTextComplete, true);
  assert.equal((await find("Forest")).matches.length, 1);
  assert.equal((await find("Long text")).matches.length, 0);
  await run('document.querySelector("dialog").appendChild(document.createElement("input")); true');
  assert.equal((await snapshot(2)).dialogTextComplete, false);
  await run('document.querySelector("dialog input").remove(); true');
  assert.equal(detail.statusText, "");
  assert.deepEqual(detail.elements.map(el => el.name), ["Close"]);
  assert.match(detail.text, /Record 45\nHabitat\nForest/);
  assert.doesNotMatch(detail.text, /Long text/);
  await run('document.querySelector("dialog").close()');
  const again = await snapshot(3);
  assert.equal(again.elements.find(el => el.name === "Region").value, "Any");
  assert.equal(again.modal, false);
  assert.equal(await run('document.querySelectorAll("[data-test-ref^=g2]").length'), 0);
  await run(`const prefix = 'A'.repeat(120);
    topic.replaceChildren(new Option(prefix), new Option(prefix + ' east'));
    topic.selectedIndex = 1;
    true;`);
  const label = (await snapshot(4)).elements.find(el => el.name === "Topic");
  assert.equal(label.value, "A".repeat(120) + " east");
  assert.match(label.options, /, …$/);
  await run(`topic.options[1].text = prefix + 'B'.repeat(200);
    for (let i = 0; i < 20; ++i) document.body.append(topic.cloneNode(true));
    true;`);
  const longPage = await snapshot(5);
  assert.equal(longPage.elements.find(el => el.name === "Topic").value, "…");
  assert.ok(longPage.elements.reduce((n, el) => n + (el.options || "").length, 0) <= 1200);
  await run(`const component = document.createElement("article");
    document.body.append(component);
    const shell = component.attachShadow({mode:"open"});
    shell.innerHTML = '<dialog><p>Invoice 4501</p><button>Close</button></dialog>';
    shell.querySelector("dialog").showModal();
    true;`);
  const nested = await snapshot(6);
  assert.equal(nested.modal, true);
  assert.deepEqual(nested.elements.map(el => el.name), ["Close"]);
  assert.equal((await find("Invoice 4501")).matches.length, 1);
  assert.equal((await find("32 results")).matches.length, 0);
  await run('shell.querySelector("p").innerText = "Row ".repeat(3000); true');
  assert.equal((await snapshot(7)).dialogTextComplete, false);
  await run(`shell.querySelector("p").innerText = "Expired invoice";
    const dialog = shell.querySelector("dialog");
    dialog.close();
    document.querySelector("#long").remove();
    document.querySelectorAll("select").forEach(el => el.remove());
    const info = document.createElement("aside");
    info.innerHTML = "<style>/* Style text */</style>Visible label<span hidden>Hidden note</span>";
    shell.append(info);
    true;`);
  assert.equal((await find("32 results")).matches.length, 1);
  assert.equal((await find("Expired invoice")).matches.length, 0);
  const closed = await snapshot(8);
  assert.doesNotMatch(closed.text, /Expired invoice|Hidden note|Style text/);
  assert.match(closed.text, /Visible label/);
  assert.equal((await find("Hidden note")).matches.length, 0);
  assert.equal((await find("Visible label")).matches.length, 1);
  await run(`const nestedHost = document.createElement("section");
    dialog.append(nestedHost);
    const fields = nestedHost.attachShadow({mode:"open"});
    dialog.showModal();
    true;`);
  for (const field of ["<div contenteditable>Title</div>",
                       '<div contenteditable="plaintext-only">Title</div>', "<canvas></canvas>"]) {
    await run("fields.innerHTML = " + JSON.stringify(field) + "; true");
    assert.equal((await snapshot(9)).dialogTextComplete, false, field);
  }
  await run('fields.innerHTML = "<span>Read this</span>"; true');
  const summary = await snapshot(10);
  assert.equal(summary.dialogTextComplete, true);
  assert.match(summary.text, /Read this/);
  // An accessible name may come from the contents of another control.
  // Only clean names belong on live and saved activity lines.
  await run(`document.body.innerHTML = \`
    <span id="notes" contenteditable>Draft notes</span>
    <button aria-labelledby="notes"></button>
    <textarea id="memo">Staff only</textarea><button aria-labelledby="memo"></button>
    <label id="choice">Customer<select aria-labelledby="choice"><option>Rowan</option></select></label>
    <button>Rowan</button>
    <button aria-haspopup="listbox">Other customer</button>
    <input aria-label="Topic" value="My topic">
    <button>My topic</button>
    <button>Search for My topic</button><button>Remove Rowan</button>
    <button>Send Draft notes</button>
    <span id="save">Save changes</span><button aria-labelledby="save"></button>\``);
  const names = (await snapshot(77)).elements.filter(el => el.namedControl).map(el => el.name);
  assert.deepEqual(names, ["Topic", "Save changes"]);

  // Use Chromium's native controls and the same fill path as the app.
  const { perform } = require("../../../src/gaia/apps/webui/services/browser-pane/input.cjs");
  const frame = win.webContents.mainFrame;
  const ctx = { exec: (target, code) => target.executeJavaScript(code) };
  const choose = text => perform({ ctx, frame, selector: "#plan", action: { kind: "fill", text } });
  await run(`document.body.innerHTML = \`
    <select id="plan" aria-label="Plan">
      <option value="none">None</option>
      <option value="1">Economy</option>
      <option value="1" label="Business">B</option>
      <option disabled>Private</option>
      <optgroup label="Restricted" disabled><option>Special</option></optgroup>
      <option hidden>Old</option>
      <option>Plus</option><option>Plus</option>
      <option>US</option><option>Us</option>
      <option style="display:none">Hidden</option>
      <optgroup label="Legacy" hidden><option>Legacy</option></optgroup>
      <option aria-disabled="true">Unavailable</option>
    </select>\`;
    const plan = document.querySelector("#plan");
    const events = [];
    for (const e of ["input", "change"]) plan.addEventListener(e, event => events.push(event.type));
    true;`);
  await choose("business");
  assert.equal(await run("plan.selectedIndex"), 2, "different labels can share the same option value");
  assert.deepEqual(await run("events.slice()"), ["input", "change"]);
  await choose("Business");
  assert.deepEqual(await run("events.slice()"), ["input", "change"], "no repeated actions on an unchanged field");
  for (const name of ["Special", "Private", "Old", "Plus", "us", "Missing", "Hidden", "Legacy", "Unavailable"]) {
    await assert.rejects(choose(name), { code: "not_actionable" });
    assert.equal(await run("plan.selectedIndex"), 2, name);
    assert.equal(await run("events.length"), 2, name);
  }
  await choose("Us");
  assert.equal(await run("plan.selectedIndex"), 9);
  await run("plan.multiple = true; true");
  await choose("Economy");
  assert.deepEqual(await run("Array.from(plan.selectedOptions, o => o.label)"), ["Economy", "Us"]);
  ctx.cursor = { moveTo: () => run("plan.disabled = true; true") };
  await assert.rejects(choose("Business"), { code: "not_actionable" });
  assert.deepEqual(await run("Array.from(plan.selectedOptions, o => o.label)"), ["Economy", "Us"]);
  ctx.cursor.moveTo = () => run("plan.hidden = true; true");
  await run("plan.disabled = false; true");
  await assert.rejects(choose("Business"), { code: "not_actionable" });
  assert.equal(await run("events.length"), 6);
  await run("plan.hidden = false; true");
  ctx.cursor.moveTo = () => run(`const cover = document.createElement("dialog");
    cover.innerText = "Confirm";
    document.body.append(cover);
    cover.showModal();
    true;`);
  await assert.rejects(choose("Business"), { code: "not_actionable" });
  assert.deepEqual(await run("Array.from(plan.selectedOptions, o => o.label)"), ["Economy", "Us"]);
  assert.equal(await run("events.length"), 6);
  await run("cover.close(); true");
  delete ctx.cursor;
  // Both frames share an origin. A parent modal that appears during
  // pointer movement must still prevent a change to the covered child.
  await run(`const embedded = document.createElement("iframe");
    document.body.prepend(embedded);
    const child = embedded.contentDocument;
    child.body.innerHTML = '<select id="seat"><option>Desk</option><option>Booth</option></select>';
    const seat = child.querySelector("#seat");
    const picks = [];
    seat.addEventListener("input", () => picks.push("input"));
    seat.addEventListener("change", () => picks.push("change"));
    true;`);
  const inside = frame.frames[0];
  assert.ok(inside);
  ctx.frameSite = () => "https://same.example";
  ctx.landing = async () => "https://same.example";
  const chooseSeat = text => perform({ ctx, frame: inside, selector: "#seat", action: { kind: "fill", text } });
  await chooseSeat("Booth");
  assert.equal(await run("seat.selectedIndex"), 1);
  ctx.cursor = { moveTo: () => run("cover.showModal(); true") };
  await assert.rejects(chooseSeat("Desk"), { code: "not_actionable" });
  assert.equal(await run("seat.selectedIndex"), 1);
  assert.deepEqual(await run("picks.slice()"), ["input", "change"]);
  // Use real CDP input. The target can disappear during the click, and
  // the page can focus a different field between insertion and Enter.
  delete ctx.cursor;
  await run(`document.body.innerHTML = \`
    <input id="first" value="before"><input id="other" value="untouched">
    <button id="apply">Apply</button>
    <dialog><button id="different" style="position:fixed;inset:0">Different</button></dialog>\`;
    const firstBox = document.querySelector("#first"), otherBox = document.querySelector("#other");
    const submissions = [];
    document.addEventListener("keydown", e => submissions.push(e.key));
    document.querySelector("#different").onclick = () => submissions.push("wrong button");
    true;`);
  const debuggerApi = win.webContents.debugger;
  debuggerApi.attach("1.3");
  ctx.send = (method, params) => debuggerApi.sendCommand(method, params);
  ctx.focusedFrame = () => win.webContents.focusedFrame || frame;
  const fillField = (text, pressEnter = false) =>
    perform({ ctx, frame, selector: "#first", action: { kind: "fill", text, pressEnter } });
  await fillField("ok");
  assert.equal(await run("firstBox.value"), "ok");
  await run("firstBox.addEventListener('click', () => firstBox.autocomplete = 'current-password', { once: true }); true");
  await assert.rejects(fillField("private"), { code: "not_actionable" });
  assert.equal(await run("firstBox.value"), "ok");
  await run("firstBox.removeAttribute('autocomplete'); firstBox.addEventListener('input', () => firstBox.setAttribute('aria-label', 'Password'), { once: true }); true");
  await assert.rejects(fillField("still ok", true), { code: "not_actionable" });
  assert.deepEqual(await run("submissions.slice()"), []);
  await run("firstBox.removeAttribute('aria-label'); firstBox.value = 'ok'; true");
  await run("firstBox.addEventListener('click', () => otherBox.focus(), { once: true }); true");
  await assert.rejects(fillField("private"), { code: "not_actionable" });
  assert.deepEqual(await run("[firstBox.value, otherBox.value]"), ["ok", "untouched"]);
  await run("firstBox.addEventListener('input', () => otherBox.focus(), { once: true }); true");
  await assert.rejects(fillField("typed", true), { code: "not_actionable" });
  assert.deepEqual(await run("[firstBox.value, otherBox.value, ...submissions]"), ["typed", "untouched"]);
  await run("firstBox.addEventListener('click', () => { firstBox.remove(); otherBox.focus(); }, { once: true }); true");
  await assert.rejects(fillField("private"), { code: "not_actionable" });
  assert.equal(await run("otherBox.value"), "untouched");
  ctx.cursor = { moveTo: () => run("document.querySelector('dialog').showModal(); true"), pulse: async () => {} };
  await assert.rejects(perform({ ctx, frame, selector: "#apply", action: { kind: "click" } }), { code: "not_actionable" });
  assert.deepEqual(await run("submissions.slice()"), []);
  delete ctx.cursor;
  await run(`document.body.innerHTML = \`
    <label id="choice" style="display:block;position:relative;margin-top:160px;width:160px">
      <input id="box" type="checkbox"> Add note
      <a id="overlay" href="#other" style="display:none;position:absolute;inset:0"><span>More details</span></a>
    </label>\`;
    const choice = document.querySelector("#choice"), overlay = document.querySelector("#overlay");
    overlay.onclick = e => { e.preventDefault(); submissions.push("wrong link"); };
    choice.addEventListener("mousemove", () => { overlay.style.display = "block"; }, { once: true });
    true;`);
  const clickBox = () => perform({ ctx, frame, selector: "#box", action: { kind: "click" } });
  await assert.rejects(clickBox(), { code: "not_actionable" });
  assert.deepEqual(await run("[document.querySelector('#box').checked, ...submissions]"), [false]);
  await run("overlay.remove(); true");
  await clickBox();
  assert.equal(await run("document.querySelector('#box').checked"), true);
  debuggerApi.detach();
  // The same form can supply several fields in one model response. Only
  // unchanged controls in the same document should retain their refs.
  await run(`document.body.innerHTML = \`
    <form id="shipment">
      <label>Tracking number<input id="tracking"></label>
      <label>Carrier<select id="carrier"><option>All</option><option>Post</option></select></label>
      <label>Region<select id="region"><option>Any</option><option>North</option></select></label>
      <button id="go">Search</button>
    </form>
    <dialog><label>Carrier<select><option>All</option></select></label></dialog>\`; true;`);
  const readForm = async (gen, editing = true) => {
    const args = { attr: "data-test-ref", gen, maxNameChars: 120, maxElements: 120, maxTextChars: 4000,
      formObservation: editing ? "edit" : "read" };
    const code = `(${snapshotJs})(${JSON.stringify(args)}, globalThis.formState ??= {})`;
    const result = await win.webContents.executeJavaScriptInIsolatedWorld(258, [{ code }], false);
    return result.elements.map(el => el.ref);
  };
  const first = await readForm(20, false);
  assert.equal(first.length, 4);
  await run("document.querySelector('#tracking').value = 'AB12'");
  const second = await readForm(21);
  assert.notEqual(second[0], first[0], "edited field");
  assert.equal(second[1], first[1], "unchanged carrier");
  assert.equal(second[2], first[2], "unchanged region");
  assert.notEqual(second[3], first[3], "never keep a submit button");
  await run("document.querySelector('#carrier').selectedIndex = 1");
  const third = await readForm(22);
  assert.notEqual(third[1], first[1]);
  assert.equal(third[2], first[2], "third field is still addressable");
  assert.equal(await run("document.querySelector('#region').getAttribute('data-test-ref')"), first[2]);
  await run("document.querySelector('#region').replaceWith(document.querySelector('#region').cloneNode(true)); true");
  const copied = await readForm(23);
  assert.notEqual(copied[2], first[2], "replacement with copied attributes");
  await run("document.querySelector('#carrier').setAttribute('aria-label', 'Deliver to'); true");
  const renamed = await readForm(24);
  assert.notEqual(renamed[1], copied[1], "repurposed field");
  await run("document.querySelector('#carrier').disabled = true; true");
  const disabled = await readForm(25);
  assert.notEqual(disabled[1], renamed[1], "disabled field");
  await run("document.querySelector('dialog').showModal(); true");
  const modalFields = await readForm(26);
  assert.equal(modalFields.length, 1);
  assert.ok(!disabled.includes(modalFields[0]));
  await run("document.querySelector('dialog').close(); true");
  const back = await readForm(27);
  assert.ok(back.every(ref => !disabled.includes(ref)), "no reuse across dialogs");
  const fresh = await readForm(28, false);
  assert.ok(fresh.every(ref => !back.includes(ref)), "explicit refresh or user intervention");
  const gap = await readForm(30);
  assert.ok(gap.every(ref => !fresh.includes(ref)), "an intervening observation in another tab");
  assert.notEqual(gap[0], fresh[0], "filled text is never retained");
  await run("document.querySelector('#region').options[1].text = 'West'");
  const options = await readForm(31);
  assert.notEqual(options[2], gap[2], "changed choices under the same label");
  await run("document.querySelector('#region').name = 'billingRegion'");
  const rebound = await readForm(32);
  assert.notEqual(rebound[2], options[2], "same label, different field");
  await run("document.querySelector('form').action = '/submit'");
  const destination = await readForm(33);
  assert.notEqual(destination[2], rebound[2], "form was repurposed");
  assert.notEqual(destination[0], rebound[0], "filled text gets a fresh ref on every edit");
  await run("document.querySelector('#tracking').value = ''");
  const empty = await readForm(34);
  const kept = await readForm(35);
  assert.equal(kept[0], empty[0], "empty text field");
  await run("document.querySelector('#tracking').type = 'password'");
  const secret = await readForm(36);
  assert.notEqual(secret[0], kept[0], "changed to password");
  assert.notEqual((await readForm(37))[0], secret[0], "empty password field");
  await run("document.querySelector('dialog').showModal(); true");
  const current = await readForm(38);
  assert.deepEqual(await readForm(39), current, "same open dialog");
  await run(`document.querySelector("dialog select").innerHTML =
    '<option value="N">North</option><option value="S" hidden>North</option>'; true`);
  const dupes = await readForm(40);
  await run("for (const o of document.querySelector('dialog select').options) o.hidden = !o.hidden; true");
  assert.notEqual((await readForm(41))[0], dupes[0], "a different duplicate is now visible");
  // A click, dropdown change or synthetic submit must not make an old count
  // look fresh. A real submit can expose a misleading substring match.
  await run(`document.body.innerHTML = '<form><label>Search<input id="q" value="art"></label>' +
    '<label>Team<select><option>All</option><option>East</option></select></label>' +
    '<button>Apply</button></form><div role="status">16 results</div>' +
    '<table><tr><td>8</td><td>Carton</td></tr></table>';
    document.querySelector('form').onsubmit = event => event.preventDefault(); true;`);
  const readStatus = async (gen, clickedRef = "") => {
    const args = { attr: "data-test-ref", gen, clickedRef, maxNameChars: 120, maxElements: 120, maxTextChars: 4000,
      formObservation: "read" };
    const code = `(${snapshotJs})(${JSON.stringify(args)}, globalThis.formState ??= {})`;
    return win.webContents.executeJavaScriptInIsolatedWorld(258, [{ code }], false);
  };
  assert.equal((await readStatus(42)).refreshed, false);
  await run("document.querySelector('select').selectedIndex=1; document.querySelector('[role=status]').textContent='15 results'; true");
  assert.equal((await readStatus(43)).refreshed, false, "unrelated update");
  await run("document.querySelector('form').requestSubmit(); true");
  assert.equal((await readStatus(44)).refreshed, false, "status unchanged");
  await run("document.querySelector('form').dispatchEvent(new Event('submit', {bubbles:true})); " +
    "document.querySelector('[role=status]').textContent='2 results'; true");
  assert.equal((await readStatus(45)).refreshed, false, "scripted event");
  await run("document.querySelector('form').requestSubmit(); document.querySelector('[role=status]').textContent='1 result'; true");
  const applied = await readStatus(46);
  assert.equal(applied.refreshed, true);
  assert.equal(applied.elements.find(el => el.role === 'textbox').within, 'Carton');
  assert.equal((await readStatus(47)).refreshed, false, "submit consumed");
  await run("document.querySelector('#q').value='Carton'; document.querySelector('form').requestSubmit(); " +
    "document.querySelector('[role=status]').textContent='3 results'; true");
  const exact = await readStatus(48);
  assert.equal(exact.refreshed, true);
  assert.ok(!exact.elements.some(el => el.within), "a whole word");
  await run("document.querySelector('form').requestSubmit(); document.querySelector('[role=status]').textContent='4 results'; true");
  assert.equal((await readStatus(50)).refreshed, false, "intervening observation");
  await run(`document.body.insertAdjacentHTML('beforeend',
    '<form id="news"><input type="email"><button>Join</button></form><div role="alert">Ready</div>');
    document.querySelector('#news').onsubmit = e => e.preventDefault(); true;`);
  await readStatus(51);
  await run("document.querySelector('form').requestSubmit(); document.querySelector('[role=alert]').textContent='Filters saved'; true");
  assert.equal((await readStatus(52)).refreshed, false, "another live region changed");
  await run("document.querySelector('[role=alert]').remove(); true");
  await readStatus(53);
  await run("document.querySelector('#news').requestSubmit(); document.querySelector('[role=status]').textContent='5 results'; true");
  assert.equal((await readStatus(54)).refreshed, false, "unrelated form submission");
  await run("document.querySelector('form').requestSubmit(); document.querySelector('[role=status]').textContent='5 results · Updated'; true");
  assert.equal((await readStatus(55)).refreshed, false, "unchanged count within one live region");
  await run("document.querySelector('form').requestSubmit(); document.querySelector('[role=status]').textContent='0 results'; true");
  assert.equal((await readStatus(56)).refreshed, true, "new zero count");

  // Category positions use the actual buttons, not a guessed offset.
  const grouped = async (change = "", status = "4 records Showing 1–4") => {
    await run(`document.body.innerHTML = '<form><input aria-label="Find" type="search">' +
      '<select aria-label="Region"><option>All</option></select>' +
      '<select aria-label="Kind"><option>All</option><option>Change</option><option>New</option></select>' +
      '<button>Apply</button></form><div role="status">40 records</div>' +
      '<table><thead><tr><th>Item</th><th>Kind</th></tr></thead><tbody></tbody></table>';
      document.querySelector('form').onsubmit = e => e.preventDefault(); true;`);
    await readStatus(220);
    await run(`{
      const f = document.querySelector('form'), rows = document.querySelector('tbody');
      f.requestSubmit(f.querySelector('button'));
      document.querySelector('[role=status]').textContent = ${JSON.stringify(status)};
      rows.innerHTML = ["Change", "New", "New", "Change"].map((value, i) =>
        "<tr><td><button>" + (i+1) + "</button></td><td>" + value + "</td></tr>").join("");
      ${change}
      true;
    }`);
    const result = await readStatus(221);
    return result.elements.filter(el => el.groupPosition).map(el => [el.name, el.groupPosition]);
  };
  assert.deepEqual(await grouped(), [
    ["1", "Change 1 of 2"], ["2", "New 1 of 2"], ["3", "New 2 of 2"], ["4", "Change 2 of 2"],
  ]);
  const badge = "rows.rows[3].cells[1].innerHTML = '<span>Change</span>'";
  assert.deepEqual(await grouped(badge), await grouped());
  assert.deepEqual(await grouped(badge + "; rows.querySelector('span').hidden = true"), []);
  assert.deepEqual(await grouped(badge + "; rows.querySelector('span').setAttribute('role','button')"), []);
  assert.deepEqual(await grouped("", "40 records Showing 1–4"), []);
  for (const edit of [
    "rows.querySelectorAll('button').forEach(b => b.textContent = 'Pin')",
    "rows.rows[1].hidden = true",
    "rows.rows[0].cells[1].innerText = 'Unknown'",
    "rows.rows[0].cells[1].style.opacity = '0'",
    "rows.rows[0].cells[0].insertAdjacentHTML('beforeend','<button>More</button>')",
    "rows.parentNode.querySelector('th:last-child').innerText = 'Other'",
    "f.querySelectorAll('select')[1].options[1].disabled = true",
    "rows.setAttribute('aria-busy','true')",
  ]) assert.deepEqual(await grouped(edit), [], edit);

  // Only an empty, editable search in the filter form is a candidate.
  await run(`document.body.innerHTML = '<form><input aria-label="Search" type="search" value="answer" id="answer">' +
    '<input aria-label="Notes"><select aria-label="Team"><option>All</option></select></form>' +
    '<form><input type="search" aria-label="Global"></form>'; true;`);
  const emptySearches = async gen =>
    (await readStatus(gen)).elements.filter(el => el.emptySearch).map(el => el.name);
  const filledSearches = async gen =>
    (await readStatus(gen)).elements.filter(el => el.filledSearch).map(el => el.name);
  assert.deepEqual(await emptySearches(57), [], "populated search and unrelated blanks");
  assert.deepEqual(await filledSearches(57), ["Search"], "review the existing keyword");
  assert.ok(!(await readStatus(57)).elements.some(el => el.filterOrder), "no new edit map after typing");
  await run("document.querySelector('#answer').value = ''; true");
  assert.deepEqual(await emptySearches(58), ["Search"]);
  assert.deepEqual(await filledSearches(58), []);
  const groupedFields = async gen =>
    (await readStatus(gen)).elements.filter(el => el.filterOrder).map(el => [el.name, el.filterOrder]);
  assert.deepEqual(await groupedFields(58), [["Search", 1], ["Team", 2]], "exclude Notes and global search");
  await run("document.querySelector('#answer').readOnly = true; true");
  assert.deepEqual(await emptySearches(59), [], "read-only search");
  assert.deepEqual(await groupedFields(59), []);
  await run("document.querySelector('#answer').value = 'existing'; true");
  assert.deepEqual(await filledSearches(59), [], "read-only values are not editable search criteria");
  await run(`document.querySelector('#answer').readOnly = false;
    document.querySelector('form').insertAdjacentHTML('beforeend', '<input role="searchbox" aria-label="Another">'); true;`);
  assert.deepEqual(await emptySearches(60), [], "ambiguous search fields");
  assert.deepEqual(await groupedFields(60), []);
  assert.deepEqual(await filledSearches(60), [], "do not single out one of two searches");
  await run(`document.body.innerHTML = '<form><select aria-label="Team"><option>All</option></select>' +
    '<input aria-label="Title" type="search"></form><form><select aria-label="Other"><option>All</option></select></form>'; true;`);
  assert.deepEqual(await groupedFields(61), [["Team", 2], ["Title", 1]], "search before choices across DOM order");
  await run("document.querySelector('select').multiple = true; true");
  assert.deepEqual(await groupedFields(62), [], "skip multiple selection");
  await run("document.querySelector('select').multiple = false; document.querySelector('select').disabled = true; true");
  assert.deepEqual(await groupedFields(63), [], "skip disabled selection");
  await run(`document.querySelector('select').disabled = false;
    document.querySelector('select').innerHTML =
      '<option disabled>Off</option><option hidden>Secret</option><option>North, East</option>' +
      '<option style="display:none">Lost</option><option style="visibility:hidden">Gone</option>' +
      '<optgroup style="display:none"><option>Gone too</option></optgroup>' +
      '<optgroup style="visibility:hidden"><option style="visibility:visible">Hidden team</option></optgroup>' +
      Array.from({length: 25}, (_, i) => '<option>Area ' + i + '</option>').join(''); true;`);
  const regions = (await readStatus(64)).elements.find(e => e.name === 'Team');
  assert.equal(regions.filterChoices[0], 'North, East');
  assert.equal(regions.filterChoices.at(-1), 'Area 24');
  assert.equal(regions.filterChoices.length, 26, "only selectable labels, including those beyond the display cap");
  assert.ok(!regions.options.includes('Area 24'));
  await run("document.querySelector('select').innerHTML = '<option>Same</option><option>same</option>'; true");
  assert.deepEqual(await groupedFields(65), [], "ambiguous dropdown labels");

  // Two actions on the first row, an invisible row and a row with no button.
  // An unrelated counter, even after a click, does not prove list navigation.
  await run(`document.body.innerHTML = '<table><thead><tr><th>Requests</th></tr></thead><tbody>' +
    '<tr><td><button>Show</button><button>Pin</button></td></tr>' +
    '<tr hidden><td><button>Hidden</button></td></tr><tr><td>Read only</td></tr>' +
    '<tr><td><button>Show</button></td></tr></tbody></table>' +
    '<footer><p>Page 1 of 5</p><button>Next</button></footer>'; true`);
  const pageOne = await readStatus(201);
  assert.deepEqual(pageOne.elements.map(e => e.tableRow), [1, 1, 3, undefined]);
  assert.equal(pageOne.pageChanged, false);
  await run("document.querySelector('p').textContent='Page 2 of 5'; true");
  const sameRows = await readStatus(202, pageOne.elements.at(-1).ref);
  assert.equal(sameRows.pageChanged, false);
  const move = async page => run(`document.querySelector("p").textContent="Page ${page} of 5";
    document.querySelector("tbody").innerHTML='<tr><td><button>Show ${page}</button></td></tr>'; true`);
  await move(3);
  const unrelated = await readStatus(203, sameRows.elements[0].ref);
  assert.equal(unrelated.pageChanged, false);
  await move(4);
  assert.equal((await readStatus(204, unrelated.elements.at(-1).ref)).pageChanged, true);
  const repeated = await readStatus(205);
  assert.equal(repeated.pageChanged, false);
  await move(5);
  await run("document.querySelector('table').outerHTML=document.querySelector('table').outerHTML; true");
  const replaced = await readStatus(206, repeated.elements.at(-1).ref);
  assert.equal(replaced.pageChanged, false);
  await move(1);
  await run("document.body.insertAdjacentHTML('beforeend','<p>Page 4 of 5</p>'); true");
  assert.equal((await readStatus(207, replaced.elements.at(-1).ref)).pageChanged, false);
  await run("document.querySelector('tbody').insertAdjacentHTML('afterbegin','<tr><td colspan=3>Today</td></tr>'); true");
  assert.ok(!(await readStatus(208)).elements.some(e => e.tableRow));
  await run("document.querySelector('tbody tr').remove(); document.querySelector('table').setAttribute('aria-rowcount','99'); true");
  assert.ok(!(await readStatus(209)).elements.some(e => e.tableRow));
  await run("document.querySelector('table').removeAttribute('aria-rowcount'); document.body.insertAdjacentHTML('beforeend',document.querySelector('table').outerHTML); true");
  assert.ok(!(await readStatus(210)).elements.some(e => e.tableRow));

  const signedTable = '<table><thead><tr><th>Line</th><th>Net change</th><th>Price</th></tr></thead><tbody>' +
    '<tr><td><button>1</button></td><td>-1</td><td>-1.20</td></tr>' +
    '<tr><td><button>2</button></td><td>−2</td><td>0.20</td></tr>' +
    '<tr><td><button>3</button></td><td>+1</td><td>1.00</td></tr></tbody></table>';
  const signedSnapshot = async (html) => {
    await run('document.body.innerHTML = ' + JSON.stringify(html) + '; true');
    return (await readStatus(211)).text;
  };
  assert.doesNotMatch(await signedSnapshot(signedTable + '<p>Page 1 of 3</p>'), /Signed sums/);
  const subtotal = await signedSnapshot(signedTable);
  assert.match(subtotal, /Signed sums for the 3 rows on this page only: Net change = -2$/);
  assert.doesNotMatch(subtotal, /Price =|Line =/);
  const onePage = '<div role="status">3 rows</div>' + signedTable +
    '<div>Page 1 of 1</div><button disabled>Previous</button><button disabled>Next</button>';
  assert.match(await signedSnapshot(onePage), /Net change = -2$/);
  assert.match(await signedSnapshot('<div role="status">Showing 3 of 3 rows</div>' + signedTable), /Net change = -2$/);
  assert.match(await signedSnapshot(signedTable + '<p>Showing 1–3 of 3</p>'), /Net change = -2$/);
  for (const html of [signedTable.repeat(2), signedTable.replace('>−2<', '>0.5<'),
    onePage.replace('3 rows', '93 rows'), onePage.replace('Page 1 of 1', 'Page 1 of 51'),
    signedTable + '<div>Page 2/2</div>', signedTable + '<p>Showing 1–3 of 3,011</p>',
    signedTable + '<p>4-6 of 6</p>', signedTable + '<button>Next</button>',
    signedTable + '<a href="/more">Load more</a>', signedTable + '<button>Previous page</button>',
    signedTable + '<a href="/page/2">Next</a>', signedTable + '<a href="/before">Previous page</a>',
    signedTable + '<a href="/more" rel="next">→</a>', signedTable + '<p>1 to 3 of 21</p>',
    '<div role="status">Showing 3 of 93 rows</div>' + signedTable,
    '<div role="status">Displaying 3 / 90</div>' + signedTable,
    '<style>td.loss::before { content: "−" }</style>' + signedTable.replace('>−2<', ' class="loss">2<'),
    '<style>td.unit::after { content: "%" }</style>' + signedTable.replace('>−2<', ' class="unit">−2<'),
    signedTable.replace('</tbody>', '<tr><td>Total</td><td>-2</td><td>0</td></tr></tbody>'),
    signedTable.replace('>2</button>', '>Grand Total</button>'),
    signedTable.replace('>2</button>', '>Sub-total</button>'),
    signedTable.replace('<button>2</button>', 'Summary'),
    signedTable.replace('>−2<', '>01<'), signedTable.replace('>−2<', '>1,002<'),
    signedTable.replace('>−2<', '>9999999999999999<'), signedTable.replace('>−2<', '>—<'),
    signedTable.replace('>−2<', ' hidden>−2<'), signedTable.replace('>−2<', ' style="opacity:0">−2<'),
    signedTable.replace('>−2<', ' colspan="2">−2<'), signedTable.replace('Price', 'Net change'),
    signedTable.replace('<table>', '<table aria-rowcount="60">'),
    signedTable.replace('>−2<', '><span>−2</span><'), signedTable + '<p>' + 'a'.repeat(4096) + '</p>',
    signedTable.replace('>−2<', '>4<').replace('>-1<', '>1<').replace('>+1<', '>1<')]) {
    assert.doesNotMatch(await signedSnapshot(html), /Signed sums/);
  }

  // Use the native role for standalone search fields without reclassifying
  // explicit roles, password-like inputs or fields with suggestions.
  await run(`document.body.innerHTML = '<input type="SEARCH" aria-label="Find an item">' +
    '<input type="search" aria-label="Pick an item" list="items"><datalist id="items"><option>Pen</option></datalist>' +
    '<input type="search" role="textbox" aria-label="Alias">' +
    '<input type="search" autocomplete="current-password" aria-label="Secret" value="NEVER SHOW">'; true;`);
  const inputs = await readStatus(64);
  const role = name => inputs.elements.find(el => el.name === name).role;
  assert.equal(role("Find an item"), "searchbox");
  assert.notEqual(role("Pick an item"), "searchbox");
  assert.equal(role("Alias"), "textbox");
  assert.equal(role("Secret"), "password");
  assert.doesNotMatch(JSON.stringify(inputs), /NEVER SHOW/);
  win.destroy();
  console.log("FIXTURE state verified");
  app.quit();
}).catch(error => {
  console.error(error);
  app.exit(1);
});
