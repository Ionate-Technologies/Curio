/**
 * Build-time helpers for the inline-SVG charts in this folder (no client code).
 *
 * Series styles: every chart draws series index k with colour token --series-k (defined, with a
 * dark-mode variant, in LineChart.astro), dash pattern DASHES[k] and marker MARKERS[k], so a
 * series stays distinguishable without colour.
 */

export const DASHES: readonly string[] = ["none", "7 4", "2 3", "10 3 2 3", "4 2", "12 4", "1 3", "6 2 1 2"];
export const MARKERS: readonly MarkerKind[] = [
  "circle",
  "square",
  "triangle",
  "diamond",
  "cross",
  "triangle-down",
  "plus",
  "ring",
];
export const N_STYLES = DASHES.length;

export type MarkerKind =
  | "circle"
  | "square"
  | "triangle"
  | "diamond"
  | "cross"
  | "triangle-down"
  | "plus"
  | "ring";

/** One point of a line series; lo/hi (optional) draw a shaded interval band. */
export interface ChartPoint {
  x: number;
  y: number | null;
  lo?: number | null;
  hi?: number | null;
}

/**
 * A line series; `style` picks colour, dash and marker (index into DASHES/MARKERS). A `muted`
 * series (a baseline kept for reference) is drawn thinner and fainter, under the others, without
 * an interval band, and listed after them in the legend.
 */
export interface ChartSeries {
  label: string;
  points: readonly ChartPoint[];
  style: number;
  muted?: boolean;
}

/** A reference line: horizontal at y, or the diagonal y = x. */
export type RefLine = { kind: "h"; y: number; label: string } | { kind: "diag"; label: string };

/** "Nice" tick values covering [min, max] with about `count` intervals. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (min === max) {
    const pad = min === 0 ? 1 : Math.abs(min) * 0.1;
    min -= pad;
    max += pad;
  }
  const span = max - min;
  const raw = span / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
  const lo = Math.floor(min / step + 1e-9) * step;
  const hi = Math.ceil(max / step - 1e-9) * step;
  const out: number[] = [];
  for (let v = lo; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/** Digits needed to print every tick distinctly (0 for integer steps). */
export function tickDigits(ticks: readonly number[]): number {
  if (ticks.length < 2) return 0;
  const step = Math.abs((ticks[1] ?? 0) - (ticks[0] ?? 0));
  if (step === 0) return 0;
  return Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
}

/** Linear map from [d0, d1] to [r0, r1]. */
export function linear(d0: number, d1: number, r0: number, r1: number): (v: number) => number {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  return (v: number) => r0 + (v - d0) * k;
}

/** SVG path data for a marker of half-size r centred at (x, y). */
export function markerPath(kind: MarkerKind, x: number, y: number, r: number): string {
  const f = (v: number) => v.toFixed(2);
  switch (kind) {
    case "circle":
    case "ring":
      return `M${f(x - r)},${f(y)}a${f(r)},${f(r)} 0 1,0 ${f(2 * r)},0a${f(r)},${f(r)} 0 1,0 ${f(-2 * r)},0Z`;
    case "square": {
      const s = r * 0.9;
      return `M${f(x - s)},${f(y - s)}h${f(2 * s)}v${f(2 * s)}h${f(-2 * s)}Z`;
    }
    case "triangle":
      return `M${f(x)},${f(y - r * 1.15)}L${f(x + r)},${f(y + r * 0.75)}L${f(x - r)},${f(y + r * 0.75)}Z`;
    case "triangle-down":
      return `M${f(x)},${f(y + r * 1.15)}L${f(x + r)},${f(y - r * 0.75)}L${f(x - r)},${f(y - r * 0.75)}Z`;
    case "diamond":
      return `M${f(x)},${f(y - r * 1.2)}L${f(x + r * 1.2)},${f(y)}L${f(x)},${f(y + r * 1.2)}L${f(x - r * 1.2)},${f(y)}Z`;
    case "cross":
      return `M${f(x - r)},${f(y - r)}L${f(x + r)},${f(y + r)}M${f(x + r)},${f(y - r)}L${f(x - r)},${f(y + r)}`;
    case "plus":
      return `M${f(x - r * 1.2)},${f(y)}H${f(x + r * 1.2)}M${f(x)},${f(y - r * 1.2)}V${f(y + r * 1.2)}`;
  }
}

/** Markers drawn as strokes only (no fill). */
export function markerIsOpen(kind: MarkerKind): boolean {
  return kind === "cross" || kind === "plus" || kind === "ring";
}
