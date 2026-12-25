// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * The live GAIA agent cursor on one pane tab. cursor-world.js runs in a CDP
 * isolated world and renders a pointer, pill label, target highlight ring, and
 * click ripple inside a closed shadow root. Every operation fails gracefully
 * when CDP is unavailable or the page navigates mid-animation, so cursor
 * visuals can never cause an agent action to fail.
 */

"use strict";

const { CursorSession, cursorLayer } = require("./cursor-session.cjs");
const fs = require("fs");
const path = require("path");

const WORLD_SOURCE = fs.readFileSync(path.join(__dirname, "cursor-world.js"), "utf8");
const EYES_SHEET_DATA_URL = (() => {
  try {
    const pngPath = path.join(__dirname, "..", "..", "src", "assets", "gaia-eyes.png");
    const buf = fs.readFileSync(pngPath);
    return `data:image/png;base64,${buf.toString("base64")}`;
  } catch (err) {
    console.error("The browser cursor falls back to plain eyes:", err);
    return null;
  }
})();
const DEFAULT_GLIDE_MS = 420;
const DEFAULT_PULSE_MS = 220;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

class AgentCursor extends CursorSession {
  /**
   * @param {import("./cdp-session.cjs").TabCdp} cdp
   * @param {{ glideMs?: number, pulseMs?: number }} [opts]
   */
  constructor(cdp, opts = {}) {
    super(cdp, capturing => '(' + WORLD_SOURCE + ')(' + JSON.stringify({ eyesSheetUrl: EYES_SHEET_DATA_URL, capturing }) + ',' + cursorLayer.toString() + ')');
    this.glideMs = typeof opts.glideMs === "number" ? opts.glideMs : DEFAULT_GLIDE_MS;
    this.pulseMs = typeof opts.pulseMs === "number" ? opts.pulseMs : DEFAULT_PULSE_MS;
    this.lastPos = null;
  }

  /**
   * Smoothly glide the cursor to (x, y) and wait for the CSS transition.
   *
   * @param {number} x
   * @param {number} y
   * @param {{ label?: string, rect?: { x: number, y: number, width: number, height: number } | null, showRing?: boolean }} [opts]
   */
  async moveTo(x, y, opts = {}) {
    if (this.disposed) return;
    const tx = Math.round(Number(x) || 0);
    const ty = Math.round(Number(y) || 0);
    const from = this.lastPos || { x: Math.max(0, tx - 40), y: Math.max(0, ty - 40) };
    this.lastPos = { x: tx, y: ty };
    const moved = await this.show("move", {
      x: tx,
      y: ty,
      fromX: from.x,
      fromY: from.y,
      label: opts.label || "GAIA",
      rect: opts.rect || null,
      showRing: opts.showRing !== false,
      durationMs: this.glideMs,
      eyes: opts.eyes || "tool",
      mode: opts.mode || "click",
    });
    if (!moved) return;
    if (this.glideMs > 0) await sleep(this.glideMs);
  }

  /** Trigger the click ripple animation at (x, y) (or lastPos). */
  async pulse(x, y) {
    if (this.disposed) return;
    const pos =
      typeof x === "number" && typeof y === "number"
        ? { x: Math.round(x), y: Math.round(y) }
        : this.lastPos;
    if (!pos) return;
    const ok = await this.invoke("pulse", pos);
    if (ok && this.pulseMs > 0) await sleep(this.pulseMs);
  }

  /** Update the cursor pill label immediately (and show the cursor if hidden) without gliding. */
  async setStatus(label, { thinking = false, eyes } = {}) {
    if (this.disposed) return;
    await this.show("setStatus", {
      label: label || "GAIA",
      thinking: Boolean(thinking),
      eyes: eyes || (thinking ? "think" : "read"),
    });
  }
}

module.exports = { AgentCursor, DEFAULT_GLIDE_MS, DEFAULT_PULSE_MS, WORLD_SOURCE };
