// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
"use strict";

const { CursorSession, cursorLayer } = require("./cursor-session.cjs");
const INTENTS = new Set(["Open date grid", "View prices", "Departure", "Return", "Search",
  "Click", "Fill field", "Choose option", "Press key", "Scrolling"]);

// Runs in the main frame's isolated world. The overlay renders a fixed label
// and moves in viewport coordinates. Paired field refs never carry values.
function install(capturing, mount) {
  globalThis.__gaiaAgentCursor?.destroy();
  const host = document.createElement("div");
  host.ariaHidden = "true";
  host.style.cssText = "all:initial!important;position:fixed!important;inset:0 auto auto 0!important;pointer-events:none!important;z-index:2147483647!important";
  const root = host.attachShadow({ mode: "closed" });
  const layer = document.createElement("div");
  layer.style.cssText = "position:absolute;pointer-events:none;opacity:0";
  // Keep the wash on its own layer so only the glow swells on click.
  const glow = document.createElement("div");
  const stops = Array.from({ length: 17 }, (_, i) => {
    const t = i / 16;
    return "rgba(249,158,90," + (126 / 255) * Math.exp(-4.8 * t * t) + ") " + t * 100 + "%";
  });
  glow.style.cssText = "position:absolute;left:3px;top:2px;width:98px;height:98px;opacity:" +
    60 / 126 + ";background:radial-gradient(circle closest-side," + stops.join(",") + ")";
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "position:absolute;pointer-events:none";
  const tip = document.createElement("canvas");
  tip.style.cssText = "position:absolute;left:40px;top:39px;width:44px;height:44px;transform-origin:12px 12px;pointer-events:none";
  layer.append(glow, canvas, tip);
  root.append(layer);
  const top = mount?.(host, root);
  const draw = canvas.getContext("2d");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let point, animation, glowAnimation, press, timer, currentLabel;

  function paint(label) {
    const scale = Math.max(2, Math.min(devicePixelRatio || 1, 3));
    const font = '11.5px "Segoe UI Semibold","Segoe UI",sans-serif';
    draw.font = font;
    const width = Math.ceil(draw.measureText(label).width) + 43;
    const size = width + 82;
    canvas.width = Math.ceil(size * scale);
    canvas.height = Math.ceil(112 * scale);
    canvas.style.width = size + "px";
    canvas.style.height = "112px";
    draw.scale(scale, scale);
    draw.translate(52, 51);
    tip.width = tip.height = Math.ceil(44 * scale);
    const pen = tip.getContext("2d");
    pen.scale(scale, scale);
    pen.translate(12, 12);
    // Arrow geometry and colours shared with the Windows pointer and GAIA #9571.
    const arrow = new Path2D("M0 0 L15.6 7.9 Q16.5 8.5 15.4 9.3 L9.1 10.8 L6.3 16.9 Q5.6 18 4.8 16.8 Z");
    const gold = pen.createLinearGradient(0, 0, 15, 17);
    gold.addColorStop(0, "#F8D286");
    gold.addColorStop(.55, "#E5B567");
    gold.addColorStop(1, "#C89446");
    pen.fillStyle = gold;
    pen.strokeStyle = "#FFF9EC";
    pen.lineWidth = 1.75;
    pen.lineJoin = "round";
    pen.shadowColor = "rgba(0,0,0,.45)";
    pen.shadowBlur = scale * 4;
    pen.shadowOffsetY = scale * 2;
    pen.fill(arrow);
    pen.shadowColor = "transparent";
    pen.stroke(arrow);
    draw.beginPath();
    draw.roundRect(11, 18, width, 26, 13);
    draw.fillStyle = "rgba(18,17,15,.93)";
    draw.strokeStyle = "#69573D";
    draw.lineWidth = 1;
    draw.shadowColor = "rgba(0,0,0,.38)";
    draw.shadowBlur = scale * 10;
    draw.shadowOffsetY = scale * 5;
    draw.fill();
    draw.shadowColor = "transparent";
    draw.stroke();
    draw.fillStyle = "#45C8DE";
    for (const x of [21, 28]) draw.fillRect(x, 30, 3, 3);
    draw.font = font;
    draw.textBaseline = "middle";
    draw.fillStyle = "#F5F2EB";
    draw.fillText(label, 42, 31);
    currentLabel = label;
  }

  let pending, ahead;
  function cancelPreview() {
    clearTimeout(pending);
    pending = ahead = undefined;
  }

  // Begin the cue only for the model's next edit, in the very same form.
  // No scrolling, focus, value reads, events or input. The real action
  // still locates the field again, even when this preview was accurate.
  function prepare({ from, to }) {
    cancelPreview();
    if (capturing || motion.matches || !host.isConnected || from === to) return 0;
    const field = ref => document.querySelector('[data-gaia-ref="' + ref + '"]');
    const current = field(from);
    const next = field(to);
    if (!current?.form || next?.form !== current.form || next.tagName !== "SELECT") return 0;
    pending = setTimeout(() => {
      if (!host.isConnected || capturing || motion.matches || field(from) !== current ||
          field(to) !== next || !current.form || next.form !== current.form ||
          next.matches(":disabled") || next.closest('[inert],[hidden],[aria-disabled="true"]') ||
          !next.checkVisibility({ opacityProperty: true, visibilityProperty: true, contentVisibilityAuto: true })) return;
      const box = next.getBoundingClientRect();
      const x = box.left + box.width / 2, y = box.top + box.height / 2;
      if (box.width < 1 || box.height < 1 || box.left < 0 || box.top < 0 ||
          box.right > innerWidth || box.bottom > innerHeight || document.elementFromPoint(x, y) !== next) return;
      const delay = move({ x, y, label: "Choose option" });
      ahead = { x, y, arrival: performance.now() + delay };
    }, press?.playState === "running" ? 320 : 150);
    return true;
  }

  function hide({ immediate = false } = {}) {
    cancelPreview();
    glowAnimation?.cancel();
    press?.cancel();
    cancelAnimationFrame(animation);
    clearTimeout(timer);
    top?.stop();
    layer.style.opacity = "0";
    if (immediate || motion.matches) host.remove();
    else timer = setTimeout(() => host.remove(), 130);
    return true;
  }

  function pulse() {
    if (!motion.matches && host.isConnected) {
      glowAnimation?.cancel();
      press?.cancel();
      press = tip.animate([{ transform: "scale(1)" }, { transform: "scale(.78)" },
        { transform: "scale(1)" }], { duration: 320, easing: "ease-in-out" });
      const rest = { opacity: 60 / 126, transform: "scale(1)" };
      glowAnimation = glow.animate([rest, { opacity: 1, transform: "scale(1.24)" }, rest],
        { duration: 320, easing: "ease-in-out" });
    }
    return true;
  }

  function move({ x, y, label }) {
    const cue = ahead;
    cancelPreview();
    if (cue && label === "Choose option" && host.isConnected && !capturing &&
        Math.hypot(cue.x - x, cue.y - y) <= 1 && performance.now() < cue.arrival + 500)
      return Math.max(0, Math.ceil(cue.arrival - performance.now()));
    clearTimeout(timer);
    glowAnimation?.cancel();
    press?.cancel();
    cancelAnimationFrame(animation);
    if (!host.isConnected) document.documentElement.append(host);
    top?.start();
    layer.style.visibility = capturing ? "hidden" : "visible";
    if (label !== currentLabel) paint(label);
    layer.style.transition = motion.matches ? "none" : "opacity 120ms ease";
    layer.style.opacity = "1";
    const a = point || { x: innerWidth / 2, y: innerHeight / 2 };
    const start = performance.now();
    const duration = motion.matches ? 0 : Math.min(320, 120 + Math.hypot(x - a.x, y - a.y) / 7);
    function step(now) {
      const t = duration ? Math.min(1, Math.max(0, (now - start) / duration)) : 1;
      const f = t ** 3 * (10 + t * (6 * t - 15));
      point = { x: a.x + (x - a.x) * f, y: a.y + (y - a.y) * f };
      layer.style.transform = "translate3d(" + (point.x - 52) + "px," + (point.y - 51) + "px,0)";
      if (t < 1) animation = requestAnimationFrame(step);
    }
    step(start);
    return Math.ceil(duration) + (motion.matches ? 0 : 85);
  }

  function setVisible(visible) {
    if (!visible) cancelPreview();
    capturing = !visible;
    layer.style.visibility = capturing ? "hidden" : "visible";
    return true;
  }

  function destroy() {
    hide({ immediate: true });
    window.removeEventListener("pagehide", destroy);
    delete globalThis.__gaiaAgentCursor;
    return true;
  }

  window.addEventListener("pagehide", destroy, { once: true });
  globalThis.__gaiaAgentCursor = { move, prepare, pulse, hide, setVisible, destroy };
  return true;
}

class PanePointer extends CursorSession {
  constructor(cdp) {
    super(cdp, capturing => "(" + install.toString() + ")(" + capturing + "," + cursorLayer.toString() + ")");
  }

  async command(operation, x, y, label) {
    if (operation === "move") {
      const delay = await this.show("move", { x, y, label: INTENTS.has(label) ? label : "GAIA" });
      return typeof delay === "number" ? delay : 0;
    }
    if (operation === "prepare" && this.visible && !this.captureDepth &&
        [x, y].every(ref => typeof ref === "string" && /^g\d{1,10}e\d{1,3}$/.test(ref)))
      await this.invoke("prepare", { from: x, to: y });
    if (operation === "pulse" && this.visible) await this.invoke("pulse");
    if (operation === "hide") await this.hide({ immediate: true });
    return 0;
  }
}
module.exports = { PanePointer, install };
