// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
"use strict";

const crypto = require("crypto");

/**
 * One isolated cursor world per tab. The pane and the legacy cursor have
 * different renderers but must agree on takeover, navigation and captures.
 * Cosmetic failures can skip a preview. Never give a model an unverified image.
 */
class CursorSession {
  constructor(cdp, source) {
    this.cdp = cdp;
    this.source = source;
    this.worldName = "gaia-agent-cursor-" + crypto.randomBytes(6).toString("hex");
    this.contextId = null;
    this.visible = false;
    this.page = 0;
    this.hideEpoch = 0;
    this.showSeq = 0;
    this.captureDepth = 0;
    this.captureGeneration = 0;
    this.injectingPromise = null;
    this.needsCleanup = false;
    this.disposed = false;
  }

  // Losing a CDP reply does not imply that its overlay left the document.
  // Re-enter the same named world and retire any old overlay on the next use.
  forgetWorld() {
    if (this.contextId !== null) this.needsCleanup = true;
    this.contextId = null;
  }

  async ensureInjected() {
    if (this.disposed || !this.cdp || this.cdp.suspendedForAuth) return false;
    if (this.injectingPromise) return this.injectingPromise;
    if (this.contextId !== null) return true;
    const page = this.page;
    const current = () => !this.disposed && page === this.page;
    this.injectingPromise = (async () => {
      try {
        const tree = await this.cdp.send("Page.getFrameTree");
        const frameId = tree?.frameTree?.frame?.id;
        if (!current() || !frameId) return false;
        const world = await this.cdp.send("Page.createIsolatedWorld", {
          frameId,
          worldName: this.worldName,
          grantUniveralAccess: false,
        });
        if (!current() || !world?.executionContextId) return false;
        this.contextId = world.executionContextId;
        const installed = await this.evalInWorld(this.source(this.captureDepth > 0));
        if (!current()) return false;
        if (installed !== true) throw new Error("Cursor installation was not confirmed");
        this.needsCleanup = false;
        return true;
      } catch (err) {
        if (current()) {
          this.forgetWorld();
          this.cdp.logger?.error("[browser-pane] Could not install the pointer: " + err.message);
        }
        return false;
      } finally {
        if (page === this.page) this.injectingPromise = null;
      }
    })();
    return this.injectingPromise;
  }

  async evalInWorld(expression, evaluate = params => this.cdp.send("Runtime.evaluate", params)) {
    const res = await evaluate({
      expression,
      contextId: this.contextId,
      returnByValue: true,
    });
    if (res?.exceptionDetails) {
      const d = res.exceptionDetails;
      throw new Error(d.exception?.description || d.text || "Cursor script failed");
    }
    return res?.result?.value;
  }

  async invoke(method, arg) {
    const epoch = this.hideEpoch;
    const seq = this.showSeq;
    const current = () => !this.disposed && epoch === this.hideEpoch && seq === this.showSeq;
    const expr = "globalThis.__gaiaAgentCursor && globalThis.__gaiaAgentCursor." + method + "(" + JSON.stringify(arg) + ")";
    // A context can expire between actions. Retry once, only for the current intent.
    for (let attempt = 0; attempt < 2 && current(); attempt++) {
      if (this.contextId === null || this.injectingPromise) {
        if (!await this.ensureInjected() || !current()) return false;
      }
      const id = this.contextId;
      try {
        const value = await this.evalInWorld(expr);
        if (value === true || Number.isFinite(value)) return value;
      } catch (err) {
        if (attempt && current()) this.cdp.logger?.error("[browser-pane] Pointer update failed: " + err.message);
      }
      if (!current() || this.contextId !== id) return false;
      this.forgetWorld();
    }
    return false;
  }

  async show(method, arg) {
    if (this.disposed) return false;
    const epoch = this.hideEpoch;
    const seq = ++this.showSeq;
    const result = await this.invoke(method, arg);
    if (this.disposed || this.showSeq !== seq) return false;
    if (this.hideEpoch !== epoch) {
      if (this.contextId !== null) await this.hide({ immediate: true });
      return false;
    }
    this.visible = result !== false;
    return result;
  }

  async hide({ immediate = false } = {}) {
    const epoch = ++this.hideEpoch;
    const seq = this.showSeq;
    const id = this.contextId;
    this.visible = false;
    if (this.contextId === null || this.disposed) return;
    try {
      const hidden = await this.evalInWorld("globalThis.__gaiaAgentCursor && globalThis.__gaiaAgentCursor.hide(" + JSON.stringify({ immediate }) + ")");
      if (hidden !== true) throw new Error("Cursor hide was not confirmed");
    } catch (err) {
      if (epoch !== this.hideEpoch || seq !== this.showSeq || id !== this.contextId || this.disposed) return;
      this.cdp.logger?.error("[browser-pane] Retiring the pointer after a failed hide: " + err.message);
      this.retire();
    }
  }

  async setCaptureVisibility(visible) {
    if (this.disposed) return;
    if (!visible && this.needsCleanup && !await this.ensureInjected()) {
      throw new Error("Could not clear the previous pointer for this screenshot.");
    }
    if (this.contextId === null) return;
    const page = this.page;
    const generation = this.captureGeneration;
    const id = this.contextId;
    const apply = async () => {
      const ok = await this.evalInWorld(
        "globalThis.__gaiaAgentCursor && globalThis.__gaiaAgentCursor.setVisible(" + visible + ")",
      );
      if (ok !== true) throw new Error("Could not verify the cursor for this screenshot.");
    };
    const canRelease = () => visible && !this.disposed && this.captureDepth === 0 &&
      generation === this.captureGeneration && page === this.page && id === this.contextId;
    try {
      await apply();
    } catch (err) {
      // A move during capture inherits the suppression in this world. Restore
      // it even after a newer move, but never during a newer screenshot.
      if (!canRelease()) throw err;
      this.cdp.logger?.warn?.("[browser-pane] Retrying cursor restore: " + err.message);
      try {
        await apply();
      } catch (retryError) {
        if (canRelease()) this.retire();
        throw retryError;
      }
    }
  }

  async withHidden(fn) {
    if (!this.captureDepth) this.captureGeneration++;
    this.captureDepth++;
    try {
      await this.setCaptureVisibility(false);
      return await fn();
    } finally {
      this.captureDepth--;
      if (!this.captureDepth) await this.setCaptureVisibility(true);
    }
  }

  // A navigation may be cancelled or turn into a download. Explicitly retire
  // the old cursor even if the original document ends up staying on screen.
  retire(evaluate) {
    const page = ++this.page;
    this.hideEpoch++;
    this.showSeq++;
    this.injectingPromise = null;
    this.visible = false;
    if (this.contextId === null) return;
    const destroyed = !this.cdp.suspendedForAuth && this.evalInWorld(
      "globalThis.__gaiaAgentCursor && globalThis.__gaiaAgentCursor.destroy()", evaluate,
    );
    this.forgetWorld();
    if (destroyed) {
      return destroyed.then(ok => {
        if (page === this.page && ok === true && this.contextId === null) this.needsCleanup = false;
      }, () => {
        // A destroyed execution context is expected on navigation. Keep
        // needsCleanup set until we can confirm a clean world.
      });
    }
  }

  onNavigationStarted() {
    this.retire();
  }

  async dispose() {
    if (this.disposed) return;
    this.disposed = true;
    await this.retire();
  }
}

// Passed as source to both isolated cursor renderers. A z-index cannot
// paint above Chromium's top layer. Lift just the overlay inside the closed
// shadow root, without moving the site's dialog or dismissing its popovers.
function cursorLayer(host, root) {
  if (typeof host.showPopover !== "function") return null;
  let active = false;
  let layer;
  function lift() {
    if (!host.isConnected) return;
    if (!layer) {
      layer = document.createElement("div");
      layer.style.cssText = "all:initial;position:fixed;inset:0;display:block;pointer-events:none;overflow:visible";
      layer.inert = true;
      layer.popover = "manual";
      while (root.firstChild) layer.appendChild(root.firstChild);
      root.appendChild(layer);
    } else if (layer.matches(":popover-open")) {
      layer.hidePopover();
    }
    layer.showPopover();
  }
  function opened(event) {
    if (event.newState === "open" && event.target !== host &&
        event.target.matches?.("dialog:modal, :popover-open")) lift();
  }
  // A shadow dialog's toggle event stays in its shadow tree. Focus
  // crosses that boundary. Walk only the focused branch, including when
  // resuming inside an already open dialog. Never poll the document.
  let focusedLayer;
  function focused() {
    let target = document.activeElement;
    let current;
    while (target?.shadowRoot) {
      target = target.shadowRoot.activeElement;
      current = target?.closest("dialog:modal, :popover-open") || current;
    }
    if (current && current !== focusedLayer) lift();
    focusedLayer = current;
  }
  function start() {
    if (active) {
      focused();
      return;
    }
    active = true;
    document.addEventListener("toggle", opened, true);
    document.addEventListener("focusin", focused, true);
    focused();
    if (!focusedLayer && document.querySelector("dialog:modal, :popover-open")) lift();
  }
  function stop() {
    active = false;
    focusedLayer = undefined;
    document.removeEventListener("toggle", opened, true);
    document.removeEventListener("focusin", focused, true);
  }
  return { start, stop };
}

module.exports = { CursorSession, cursorLayer };
