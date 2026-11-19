/**
 * ErrorOverTime: a small inline-SVG line chart of prediction error versus frame, with a cursor
 * line that a page can sync to a replay player. Vanilla TypeScript, no chart library.
 *
 *   const chart = new ErrorOverTimeChart(rootElement, {
 *     title: "Mean position error per frame",
 *     onSeek: (frame) => player.setFrame(frame),     // optional: click or drag on the plot
 *   });
 *   chart.setData({ series, history: 2, markers: contactFrames, unit: "px" });
 *   chart.setCursor(frame);                            // e.g. from player.onFrame
 *
 * The chart builds its own DOM inside `root`: a legend (line style and colour per series), the
 * SVG (with <title> and <desc>), a one-line readout of the values at the cursor (or at the
 * hovered frame), a text summary and a collapsible data table. Series colours are any CSS colour
 * strings; pass custom properties (e.g. "var(--series-graph)") so the page can set them per theme.
 * Every series also has its own line style (solid, dashed, dotted), so identity never rests on
 * colour alone.
 */

import type { Frames } from "../../lib/replay";

export type LineStyle = "solid" | "dashed" | "dotted";

export interface ErrorSeries {
  /** Machine name, used for keys. */
  name: string;
  /** Human label shown in the legend, readout and table. */
  label: string;
  /** One value per frame (non-finite values leave a gap). */
  values: readonly number[];
  /** Any CSS colour, ideally a custom property set per theme. */
  colour: string;
  style: LineStyle;
}

export interface ErrorChartData {
  series: readonly ErrorSeries[];
  /** Frames 0..history-1 were given to the models (shaded as "observed"). */
  history: number;
  /** Frames to mark under the axis (here: frames where a collision began). */
  markers: readonly number[];
  /** Unit of the values, e.g. "px". */
  unit: string;
}

export interface ErrorChartOptions {
  /** Accessible title of the chart. */
  title: string;
  /** Label of the frame markers in the legend (default "Collision began"). */
  markerLabel?: string;
  /** Called when the visitor clicks or drags on the plot, with the frame under the pointer. */
  onSeek?: (frame: number) => void;
  /** Frame step of the data table rows (default 5; the last frame is always included). */
  tableStep?: number;
}

/** SVG stroke-dasharray per line style (user units = CSS px). */
export const SVG_DASH: Record<LineStyle, string> = {
  solid: "none",
  dashed: "7 4",
  dotted: "1.5 4",
};

/** Canvas setLineDash pattern per line style, matching SVG_DASH. */
export const CANVAS_DASH: Record<LineStyle, number[]> = {
  solid: [],
  dashed: [7, 4],
  dotted: [2, 4],
};

/**
 * Mean over objects of the Euclidean position error, per frame:
 * err[t] = mean_i || truth[t][i].xy - pred[t][i].xy ||. Frames past either array are NaN.
 */
export function meanPositionError(truth: Frames, pred: Frames): number[] {
  const out: number[] = [];
  for (let t = 0; t < truth.length; t++) {
    const a = truth[t];
    const b = pred[t];
    if (!a || !b || a.length === 0 || a.length !== b.length) {
      out.push(Number.NaN);
      continue;
    }
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
      const p = a[i];
      const q = b[i];
      if (!p || !q) continue;
      sum += Math.hypot(p[0] - q[0], p[1] - q[1]);
    }
    out.push(sum / a.length);
  }
  return out;
}

/** Element-wise mean of several equally long arrays (for ensembles of members). */
export function meanOf(arrays: readonly (readonly number[])[]): number[] {
  const first = arrays[0];
  if (!first) return [];
  return first.map((_, t) => {
    let s = 0;
    for (const a of arrays) s += a[t] ?? Number.NaN;
    return s / arrays.length;
  });
}

/** Short, readable number: more decimals for small values. */
export function formatError(v: number): string {
  if (!Number.isFinite(v)) return "n/a";
  const a = Math.abs(v);
  const digits = a < 10 ? 2 : a < 100 ? 1 : 0;
  return v.toFixed(digits);
}

const SVG_NS = "http://www.w3.org/2000/svg";
const STYLE_ID = "eot-chart-styles";
let uid = 0;

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number> = {},
  style?: string,
): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (style) el.setAttribute("style", style);
  return el;
}

function html<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

/** Tick step of 1, 2 or 5 times a power of ten giving about `count` ticks up to `max`. */
function niceStep(max: number, count: number): number {
  const raw = max / Math.max(1, count);
  const pow = 10 ** Math.floor(Math.log10(raw));
  const f = raw / pow;
  const m = f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10;
  return m * pow;
}

/** One-time global styles for the chart's DOM (scoped by the .eot prefix). */
function injectStyles(): void {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
.eot { position: relative; color: var(--text); }
.eot__legend { display: flex; flex-wrap: wrap; gap: var(--space-2, .5rem) var(--space-5, 1.5rem);
  margin: 0 0 var(--space-3, .75rem); padding: 0; list-style: none; font-size: .9rem; }
.eot__legend li { display: inline-flex; align-items: center; gap: var(--space-2, .5rem); }
.eot__legend svg { flex: none; overflow: visible; }
.eot__plot { position: relative; touch-action: pan-y; }
.eot__plot svg { display: block; width: 100%; height: auto; overflow: visible; user-select: none; }
.eot__plot[data-seek="true"] svg { cursor: crosshair; }
.eot__axis text { font-family: var(--font-mono, monospace); font-size: 11px; fill: var(--muted); }
.eot__label { font-size: 12px; fill: var(--muted); }
@media (max-width: 40rem) {
  .eot__axis text { font-size: 12.5px; }
  .eot__label { font-size: 13px; }
}
.eot__readout { margin: var(--space-2, .5rem) 0 0; font-size: .9rem; color: var(--text);
  font-family: var(--font-mono, monospace); font-variant-numeric: tabular-nums; min-height: 1.6em; }
.eot__readout span + span::before { content: " | "; color: var(--muted); }
.eot__summary { margin: var(--space-3, .75rem) 0 0; font-size: .9rem; color: var(--muted); }
.eot__details { margin-top: var(--space-3, .75rem); font-size: .9rem; }
.eot__details summary { cursor: pointer; color: var(--text); }
.eot__tablewrap { overflow-x: auto; margin-top: var(--space-2, .5rem); max-height: 22rem; overflow-y: auto; }
.eot__table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
.eot__table th, .eot__table td { padding: .25rem .6rem; border-bottom: 1px solid var(--border);
  text-align: right; white-space: nowrap; }
.eot__table th:first-child, .eot__table td:first-child { text-align: left; }
.eot__table thead th { position: sticky; top: 0; background: var(--surface, #fff); }
.eot__table td { font-family: var(--font-mono, monospace); }
`;
  document.head.append(style);
}

export class ErrorOverTimeChart {
  private readonly opts: ErrorChartOptions;
  private readonly legend: HTMLUListElement;
  private readonly plot: HTMLDivElement;
  private readonly svgEl: SVGSVGElement;
  private readonly readout: HTMLParagraphElement;
  private readonly summary: HTMLParagraphElement;
  private readonly tableWrap: HTMLDivElement;
  private readonly titleId: string;
  private readonly descId: string;

  private data: ErrorChartData | null = null;
  private width = 0;
  private cursor = 0;
  private hover: number | null = null;
  private dragging = false;

  // Layout of the last render, for pointer mapping and cursor updates.
  private x0 = 0;
  private x1 = 0;
  private y0 = 0;
  private y1 = 0;
  private yMax = 1;
  private cursorLine: SVGLineElement | null = null;
  private hoverLine: SVGLineElement | null = null;
  private dots: SVGCircleElement[] = [];

  constructor(root: HTMLElement, opts: ErrorChartOptions) {
    injectStyles();
    this.opts = opts;
    const id = `eot-${++uid}`;
    this.titleId = `${id}-title`;
    this.descId = `${id}-desc`;

    root.classList.add("eot");
    root.replaceChildren();
    this.legend = html("ul", "eot__legend");
    this.legend.setAttribute("aria-label", "Legend");
    this.plot = html("div", "eot__plot");
    this.plot.dataset.seek = String(Boolean(opts.onSeek));
    this.svgEl = svg("svg", { role: "img", "aria-labelledby": `${this.titleId} ${this.descId}` });
    this.plot.append(this.svgEl);
    this.readout = html("p", "eot__readout");
    this.readout.setAttribute("aria-live", "off");
    this.summary = html("p", "eot__summary");
    const details = html("details", "eot__details");
    details.append(html("summary", undefined, "Data table"));
    this.tableWrap = html("div", "eot__tablewrap");
    this.tableWrap.tabIndex = 0;
    this.tableWrap.setAttribute("role", "region");
    this.tableWrap.setAttribute("aria-label", `${opts.title}: data table`);
    details.append(this.tableWrap);
    root.append(this.legend, this.plot, this.readout, this.summary, details);

    this.plot.addEventListener("pointermove", (e) => this.onPointer(e, "move"));
    this.plot.addEventListener("pointerdown", (e) => this.onPointer(e, "down"));
    this.plot.addEventListener("pointerup", (e) => this.onPointer(e, "up"));
    this.plot.addEventListener("pointercancel", () => {
      this.dragging = false;
    });
    this.plot.addEventListener("pointerleave", () => {
      if (!this.dragging) this.setHover(null);
    });

    new ResizeObserver(() => {
      const w = Math.round(this.plot.clientWidth);
      if (w > 0 && w !== this.width) {
        this.width = w;
        this.render();
      }
    }).observe(this.plot);
    this.width = Math.round(this.plot.clientWidth);
    this.render();
  }

  /** Replace the data and redraw everything. Pass null to clear. */
  setData(data: ErrorChartData | null): void {
    this.data = data;
    this.hover = null;
    this.renderLegend();
    this.renderTable();
    this.render();
  }

  /** Move the cursor line (the player's current frame). Cheap: no full redraw. */
  setCursor(frame: number): void {
    this.cursor = frame;
    this.updateCursor();
  }

  // --- Rendering -----------------------------------------------------------------------------

  private frames(): number {
    let n = 0;
    for (const s of this.data?.series ?? []) n = Math.max(n, s.values.length);
    return n;
  }

  private xOf(t: number): number {
    const n = this.frames();
    return this.x0 + ((this.x1 - this.x0) * t) / Math.max(1, n - 1);
  }

  private yOf(v: number): number {
    return this.y1 - ((this.y1 - this.y0) * v) / this.yMax;
  }

  private render(): void {
    const s = this.svgEl;
    s.replaceChildren();
    this.cursorLine = null;
    this.hoverLine = null;
    this.dots = [];
    const title = svg("title", { id: this.titleId });
    title.textContent = this.opts.title;
    const desc = svg("desc", { id: this.descId });
    desc.textContent = this.describe();
    s.append(title, desc);
    this.summary.textContent = this.describe();

    const w = Math.max(240, this.width || 600);
    const h = Math.round(Math.min(340, Math.max(220, w * 0.42)));
    s.setAttribute("viewBox", `0 0 ${w} ${h}`);
    s.setAttribute("width", String(w));
    s.setAttribute("height", String(h));

    const data = this.data;
    const n = this.frames();
    if (!data || n < 2) return;

    let max = 0;
    for (const ser of data.series) for (const v of ser.values) if (Number.isFinite(v)) max = Math.max(max, v);
    const step = niceStep(Math.max(max, 1e-6) * 1.05, h < 260 ? 4 : 5);
    this.yMax = Math.max(step, Math.ceil((max * 1.02) / step) * step);
    const yTicks: number[] = [];
    for (let v = 0; v <= this.yMax + step / 2; v += step) yTicks.push(v);
    // About one monospace character width per tick character (larger text on phones).
    const charW = w < 640 ? 8 : 7;
    const labelW = Math.max(...yTicks.map((v) => this.tickText(v, step).length)) * charW + 10;

    this.x0 = Math.max(36, labelW);
    this.x1 = w - 10;
    this.y0 = 18;
    this.y1 = h - 46;

    const axis = svg("g", { class: "eot__axis" });
    // Observed frames (given to the models).
    if (data.history > 0) {
      const xa = this.x0;
      const xb = this.xOf(Math.min(n - 1, data.history - 1));
      axis.append(
        svg(
          "rect",
          { x: xa, y: this.y0, width: Math.max(3, xb - xa), height: this.y1 - this.y0 },
          "fill: var(--surface-2)",
        ),
      );
    }
    // Horizontal grid and y labels.
    for (const v of yTicks) {
      const y = this.yOf(v);
      axis.append(
        svg("line", { x1: this.x0, x2: this.x1, y1: y, y2: y }, `stroke: var(--border); stroke-width: 1`),
      );
      const label = svg("text", { x: this.x0 - 6, y: y + 4, "text-anchor": "end" });
      label.textContent = this.tickText(v, step);
      axis.append(label);
    }
    // Collision markers: a faint line through the plot and a tick under the axis.
    for (const f of data.markers) {
      if (f < 0 || f >= n) continue;
      const x = this.xOf(f);
      axis.append(
        svg("line", { x1: x, x2: x, y1: this.y0, y2: this.y1 }, "stroke: var(--border); stroke-width: 1"),
        svg("line", { x1: x, x2: x, y1: this.y1 + 3, y2: this.y1 + 10 }, "stroke: var(--muted); stroke-width: 2"),
      );
    }
    // X axis line, ticks and labels.
    axis.append(
      svg("line", { x1: this.x0, x2: this.x1, y1: this.y1, y2: this.y1 }, "stroke: var(--border-strong); stroke-width: 1"),
    );
    const xStep = niceStep(n - 1, w < 420 ? 4 : 8);
    for (let t = 0; t <= n - 1; t += xStep) {
      const x = this.xOf(t);
      const label = svg("text", { x, y: this.y1 + 24, "text-anchor": "middle" });
      label.textContent = String(t);
      axis.append(label);
    }
    const xl = svg("text", { x: (this.x0 + this.x1) / 2, y: h - 4, "text-anchor": "middle", class: "eot__label" });
    xl.textContent = "Frame";
    const yl = svg("text", { x: this.x0, y: 10, "text-anchor": "start", class: "eot__label" });
    yl.textContent = `Mean position error (${data.unit})`;
    s.append(axis, xl, yl);

    // Series lines.
    const lines = svg("g", { "aria-hidden": "true" });
    for (const ser of data.series) {
      let d = "";
      let pen = false;
      ser.values.forEach((v, t) => {
        if (!Number.isFinite(v)) {
          pen = false;
          return;
        }
        d += `${pen ? "L" : "M"}${this.xOf(t).toFixed(1)} ${this.yOf(v).toFixed(1)}`;
        pen = true;
      });
      lines.append(
        svg(
          "path",
          { d, fill: "none" },
          `stroke: ${ser.colour}; stroke-width: 2; stroke-dasharray: ${SVG_DASH[ser.style]}; stroke-linejoin: round; stroke-linecap: ${ser.style === "dotted" ? "round" : "butt"}`,
        ),
      );
    }
    s.append(lines);

    // Hover and cursor marks.
    this.hoverLine = svg(
      "line",
      { y1: this.y0, y2: this.y1, visibility: "hidden" },
      "stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3 3",
    );
    this.cursorLine = svg("line", { y1: this.y0 - 4, y2: this.y1 }, "stroke: var(--text); stroke-width: 1.5");
    const dots = svg("g", { "aria-hidden": "true" });
    this.dots = data.series.map((ser) => {
      const c = svg("circle", { r: 4 }, `fill: ${ser.colour}; stroke: var(--surface); stroke-width: 2`);
      dots.append(c);
      return c;
    });
    s.append(this.hoverLine, this.cursorLine, dots);
    this.updateCursor();
  }

  private tickText(v: number, step: number): string {
    const digits = step >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(step)));
    return v.toFixed(digits);
  }

  private updateCursor(): void {
    const data = this.data;
    const n = this.frames();
    if (!data || n < 2 || !this.cursorLine) {
      this.readout.textContent = "";
      return;
    }
    const t = Math.min(n - 1, Math.max(0, Math.round(this.cursor)));
    const x = this.xOf(t);
    this.cursorLine.setAttribute("x1", String(x));
    this.cursorLine.setAttribute("x2", String(x));
    const shown = this.hover ?? t;
    data.series.forEach((ser, k) => {
      const dot = this.dots[k];
      if (!dot) return;
      const v = ser.values[shown];
      if (v === undefined || !Number.isFinite(v)) {
        dot.setAttribute("visibility", "hidden");
        return;
      }
      dot.setAttribute("visibility", "visible");
      dot.setAttribute("cx", String(this.xOf(shown)));
      dot.setAttribute("cy", String(this.yOf(v)));
    });
    if (this.hoverLine) {
      if (this.hover === null) this.hoverLine.setAttribute("visibility", "hidden");
      else {
        const hx = this.xOf(this.hover);
        this.hoverLine.setAttribute("x1", String(hx));
        this.hoverLine.setAttribute("x2", String(hx));
        this.hoverLine.setAttribute("visibility", "visible");
      }
    }
    this.renderReadout(shown, this.hover !== null && this.hover !== t);
  }

  private renderReadout(t: number, hovered: boolean): void {
    const data = this.data;
    if (!data) return;
    const parts: HTMLSpanElement[] = [];
    const head = html("span", undefined, `${hovered ? "Pointer at frame" : "Frame"} ${t}`);
    parts.push(head);
    for (const ser of data.series) {
      const v = ser.values[t];
      parts.push(html("span", undefined, `${ser.label} ${formatError(v ?? Number.NaN)} ${data.unit}`));
    }
    if (t < data.history) parts.push(html("span", undefined, "observed frame"));
    this.readout.replaceChildren(...parts);
  }

  private renderLegend(): void {
    const data = this.data;
    this.legend.replaceChildren();
    if (!data) return;
    for (const ser of data.series) {
      const li = html("li");
      const sw = svg("svg", { width: 28, height: 10, viewBox: "0 0 28 10", "aria-hidden": "true" });
      sw.append(
        svg(
          "line",
          { x1: 1, x2: 27, y1: 5, y2: 5 },
          `stroke: ${ser.colour}; stroke-width: 2.5; stroke-dasharray: ${SVG_DASH[ser.style]}; stroke-linecap: ${ser.style === "dotted" ? "round" : "butt"}`,
        ),
      );
      li.append(sw, html("span", undefined, `${ser.label} (${ser.style} line)`));
      this.legend.append(li);
    }
    if (data.markers.length > 0) {
      const li = html("li");
      const sw = svg("svg", { width: 12, height: 12, viewBox: "0 0 12 12", "aria-hidden": "true" });
      sw.append(svg("line", { x1: 6, x2: 6, y1: 1, y2: 11 }, "stroke: var(--muted); stroke-width: 2"));
      li.append(sw, html("span", undefined, `${this.opts.markerLabel ?? "Collision began"} (tick under the axis)`));
      this.legend.append(li);
    }
    if (data.history > 0) {
      const li = html("li");
      const sw = svg("svg", { width: 14, height: 12, viewBox: "0 0 14 12", "aria-hidden": "true" });
      sw.append(svg("rect", { x: 0, y: 0, width: 14, height: 12, rx: 2 }, "fill: var(--surface-2); stroke: var(--border)"));
      li.append(sw, html("span", undefined, "Observed frames"));
      this.legend.append(li);
    }
  }

  private renderTable(): void {
    const data = this.data;
    this.tableWrap.replaceChildren();
    if (!data) return;
    const n = this.frames();
    const step = Math.max(1, this.opts.tableStep ?? 5);
    const rows: number[] = [];
    for (let t = 0; t < n; t += step) rows.push(t);
    if (n > 0 && rows[rows.length - 1] !== n - 1) rows.push(n - 1);

    const table = html("table", "eot__table");
    const cap = html("caption", "visually-hidden", `${this.opts.title}, ${data.unit}, every ${step} frames`);
    const thead = html("thead");
    const hr = html("tr");
    const th0 = html("th", undefined, "Frame");
    th0.scope = "col";
    hr.append(th0);
    for (const ser of data.series) {
      const th = html("th", undefined, `${ser.label} (${data.unit})`);
      th.scope = "col";
      hr.append(th);
    }
    thead.append(hr);
    const tbody = html("tbody");
    for (const t of rows) {
      const tr = html("tr");
      const th = html("th", undefined, t < data.history ? `${t} (observed)` : String(t));
      th.scope = "row";
      tr.append(th);
      for (const ser of data.series) tr.append(html("td", undefined, formatError(ser.values[t] ?? Number.NaN)));
      tbody.append(tr);
    }
    table.append(cap, thead, tbody);
    this.tableWrap.append(table);
  }

  /** Plain-text summary: per series, the error at the last frame and the largest error. */
  private describe(): string {
    const data = this.data;
    if (!data || this.frames() < 2) return "No data loaded.";
    const last = this.frames() - 1;
    const parts = data.series.map((ser) => {
      let peak = Number.NaN;
      let at = 0;
      ser.values.forEach((v, t) => {
        if (Number.isFinite(v) && !(v <= peak)) {
          peak = v;
          at = t;
        }
      });
      const end = ser.values[last] ?? Number.NaN;
      return `${ser.label}: ${formatError(end)} ${data.unit} at the last frame (${last}), largest ${formatError(peak)} ${data.unit} at frame ${at}.`;
    });
    const markers =
      data.markers.length > 0
        ? ` ${this.opts.markerLabel ?? "A collision began"} at frame${data.markers.length > 1 ? "s" : ""} ${data.markers.join(", ")}.`
        : "";
    return `${parts.join(" ")}${markers}`;
  }

  // --- Pointer -------------------------------------------------------------------------------

  private frameAt(e: PointerEvent): number | null {
    const n = this.frames();
    if (n < 2) return null;
    const rect = this.svgEl.getBoundingClientRect();
    if (rect.width <= 0) return null;
    const vbW = this.svgEl.viewBox.baseVal?.width || rect.width;
    const x = ((e.clientX - rect.left) * vbW) / rect.width;
    const t = Math.round(((x - this.x0) / (this.x1 - this.x0)) * (n - 1));
    return Math.min(n - 1, Math.max(0, t));
  }

  private setHover(frame: number | null): void {
    this.hover = frame;
    this.updateCursor();
  }

  private onPointer(e: PointerEvent, kind: "move" | "down" | "up"): void {
    const t = this.frameAt(e);
    if (t === null) return;
    const seek = this.opts.onSeek;
    if (kind === "down" && seek && e.button === 0) {
      this.dragging = true;
      this.plot.setPointerCapture(e.pointerId);
      this.hover = null;
      seek(t);
      return;
    }
    if (kind === "up") {
      this.dragging = false;
      if (this.plot.hasPointerCapture(e.pointerId)) this.plot.releasePointerCapture(e.pointerId);
      return;
    }
    if (this.dragging && seek) {
      seek(t);
      return;
    }
    if (e.pointerType === "mouse") this.setHover(t);
  }
}
