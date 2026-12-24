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
  const snapshot = gen => run(`(${match[1]})({ attr: "data-test-ref", gen: ${gen}, maxNameChars: 120, maxElements: 120, maxTextChars: 4000 })`);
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
  assert.equal(page.elements.filter(el => el.role === "password").length, 3);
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
  win.destroy();
  console.log("FIXTURE state verified");
  app.quit();
}).catch(error => {
  console.error(error);
  app.exit(1);
});
