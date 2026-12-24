// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Run the gaiacpp snapshot script in a real Chromium renderer. DOM mocks
// cannot distinguish a native modal or a select's innerText from its value.
// node --test tests/electron/pane-state-electron.test.mjs   (Linux via xvfb-run -a)

import test from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const here = path.dirname(fileURLToPath(import.meta.url));
const webui = path.resolve(here, "../../src/gaia/apps/webui");

test("native browser observations retain the selected label, status, rows and active dialog", async () => {
  const main = path.join(here, "fixtures", "pane-state-main.cjs");
  const electron = createRequire(path.join(webui, "package.json"))("electron");
  const home = mkdtempSync(path.join(os.tmpdir(), "gaia-pane-state-"));
  try {
    const env = { ...process.env, HOME: home, USERPROFILE: home, USER_DATA: path.join(home, "app") };
    delete env.ELECTRON_RUN_AS_NODE;
    const { stdout } = await promisify(execFile)(electron, [main, "--no-sandbox"], { env, timeout: 90_000 });
    assert.match(stdout, /^FIXTURE state verified$/m);
  } finally {
    rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
});
