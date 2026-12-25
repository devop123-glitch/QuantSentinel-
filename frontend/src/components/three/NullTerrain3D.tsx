// "Null terrain": the t-distribution surface from nullSurface.ts, drawn in 3D on a 2D canvas.
//
// Why a hand-written projector and not three.js / React Three Fiber: the scene is 14 curves of
// 161 points. A perspective projection plus painter's-algorithm ordering is ~60 lines; a WebGL
// library would add ~150 KB gzipped to draw the same lines, and a GPU context for one hero.
// This module is still loaded lazily (Scene3DCard), so the landing page's first paint never
// waits for it.
//
// Performance rules from the brief: device-pixel-ratio capped at 2; the animation loop runs
// only while the canvas is on screen and the tab is visible; with prefers-reduced-motion the
// scene is drawn once, still, and ignores the pointer.

import { useEffect, useRef } from "react";

import { density, ROWS, sampleSurface, X_MAX } from "./nullSurface";
import type { SceneProps } from "./Scene3DCard";

type RGB = [number, number, number];

function readColor(name: string, fallback: RGB): RGB {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const m = /^#([0-9a-f]{6})$/i.exec(v);
  if (!m) return fallback;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const rgba = (c: RGB, a: number) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const lerp = (a: RGB, b: RGB, t: number): RGB => [0, 1, 2].map((i) => a[i] + (b[i] - a[i]) * t) as RGB;

interface Palette {
  front: RGB; // the normal curve: cyan
  back: RGB; // heaviest tails: violet
  surface: RGB;
  grid: RGB;
  label: RGB;
}

function readPalette(): Palette {
  return {
    front: readColor("--color-series-1", [34, 211, 238]),
    back: readColor("--color-series-2", [139, 92, 246]),
    surface: readColor("--color-surface", [13, 19, 33]),
    grid: readColor("--color-faint", [100, 116, 139]),
    label: readColor("--color-muted", [148, 163, 184]),
  };
}

const SURFACE = sampleSurface();
const DEPTH = 7; // world units from the back row to the front row
const HEIGHT = 10; // world units per unit of density
const WIDTH = 0.9; // world units per unit of the test statistic
const CAMERA = 14; // camera distance from the scene's centre

export default function NullTerrain3D({ still = false, className }: SceneProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let palette = readPalette();
    let w = 0;
    let h = 0;
    let dpr = 1;
    let raf = 0;
    let visible = true;
    // Pointer parallax: target and smoothed offsets in [-1, 1].
    const pointer = { tx: 0, ty: 0, x: 0, y: 0 };

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = rect.width;
      h = rect.height;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    };

    const draw = (time: number) => {
      if (w === 0 || h === 0) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      // A slow swing (one cycle every 40 s) plus a little parallax from the pointer.
      const yaw = -0.42 + (still ? 0 : 0.3 * Math.sin((2 * Math.PI * time) / 40000)) + pointer.x * 0.16;
      const pitch = 0.46 + pointer.y * 0.07;
      const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
      // Framing: at this pitch the scene spans about -0.20f (back peak) to +0.26f (front
      // baseline) around oy, and -0.41f to +0.35f around ox, so these keep it inside the
      // canvas through the whole swing.
      const f = Math.min(w * 1.1, h * 1.55);
      const ox = w * 0.52;
      const oy = h * 0.45;
      const yMid = 1.6;

      // World (x, y, z) -> screen [sx, sy, depth]. z grows toward the viewer.
      const project = (x: number, y: number, z: number): [number, number, number] => {
        const x1 = x * cy + z * sy;
        const z1 = -x * sy + z * cy;
        const y1 = y - yMid;
        const y2 = y1 * cp - z1 * sp;
        const z2 = y1 * sp + z1 * cp;
        const d = CAMERA - z2;
        return [ox + (f * x1) / d, oy - (f * y2) / d, z2];
      };
      const rowZ = (i: number) => (i / (ROWS.length - 1) - 0.5) * DEPTH;

      // Floor grid: one line per unit of the statistic, plus the front and back edges.
      ctx.lineWidth = 1;
      ctx.strokeStyle = rgba(palette.grid, 0.22);
      ctx.beginPath();
      for (let x = -X_MAX; x <= X_MAX; x += 1) {
        const a = project(x * WIDTH, 0, rowZ(0));
        const b = project(x * WIDTH, 0, rowZ(ROWS.length - 1));
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
      }
      ctx.stroke();

      // Painter's algorithm: farthest row first, so nearer curves cover the ones behind.
      const order = ROWS.map((_, i) => i).sort((a, b) => project(0, 0, rowZ(a))[2] - project(0, 0, rowZ(b))[2]);

      for (const i of order) {
        const row = ROWS[i];
        const t = i / (ROWS.length - 1); // 0 = back (ν = 2), 1 = front (normal)
        const color = lerp(palette.back, palette.front, t);
        const z = rowZ(i);
        const ys = SURFACE.ys[i];
        const top = SURFACE.xs.map((x, k) => project(x * WIDTH, ys[k] * HEIGHT, z));
        const base = SURFACE.xs.map((x) => project(x * WIDTH, 0, z));

        // 1. Occlude what is behind with the card's own surface colour.
        ctx.beginPath();
        top.forEach(([px, py], k) => (k ? ctx.lineTo(px, py) : ctx.moveTo(px, py)));
        for (let k = base.length - 1; k >= 0; k--) ctx.lineTo(base[k][0], base[k][1]);
        ctx.closePath();
        ctx.fillStyle = rgba(palette.surface, 0.94);
        ctx.fill();

        // 2. Shade the two rejection tails (|statistic| beyond the critical value).
        ctx.fillStyle = rgba(color, 0.16 + 0.14 * t);
        for (const side of [-1, 1]) {
          const idx = SURFACE.xs.map((x, k) => (side * x >= row.crit ? k : -1)).filter((k) => k >= 0);
          if (idx.length < 2) continue;
          ctx.beginPath();
          idx.forEach((k, j) => (j ? ctx.lineTo(top[k][0], top[k][1]) : ctx.moveTo(top[k][0], top[k][1])));
          for (let j = idx.length - 1; j >= 0; j--) ctx.lineTo(base[idx[j]][0], base[idx[j]][1]);
          ctx.closePath();
          ctx.fill();
        }

        // 3. The curve itself. Only the front (normal) curve glows: one accent, not all.
        ctx.beginPath();
        top.forEach(([px, py], k) => (k ? ctx.lineTo(px, py) : ctx.moveTo(px, py)));
        ctx.lineWidth = i === ROWS.length - 1 ? 1.75 : 1.15;
        ctx.strokeStyle = rgba(color, 0.45 + 0.55 * t);
        if (i === ROWS.length - 1) {
          ctx.shadowColor = rgba(color, 0.8);
          ctx.shadowBlur = 10;
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        // 4. Critical-value ticks from the floor up to the curve.
        ctx.lineWidth = 1;
        ctx.strokeStyle = rgba(color, 0.35 + 0.4 * t);
        ctx.beginPath();
        for (const side of [-1, 1]) {
          const x = side * row.crit;
          const a = project(x * WIDTH, 0, z);
          const b = project(x * WIDTH, density(x, row.nu) * HEIGHT, z);
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
        }
        ctx.stroke();
      }

      // Row labels at the two ends: the only text in the scene.
      ctx.font = "500 11px 'JetBrains Mono Variable', ui-monospace, monospace";
      ctx.fillStyle = rgba(palette.label, 0.95);
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const back = project(-X_MAX * WIDTH, 0, rowZ(0));
      const front = project(-X_MAX * WIDTH, 0, rowZ(ROWS.length - 1));
      ctx.fillText("ν = 2", back[0] - 8, back[1]);
      ctx.fillText("normal", front[0] - 8, front[1]);
    };

    const loop = (time: number) => {
      pointer.x += (pointer.tx - pointer.x) * 0.06;
      pointer.y += (pointer.ty - pointer.y) * 0.06;
      draw(time);
      raf = visible && !document.hidden ? requestAnimationFrame(loop) : 0;
    };
    const start = () => {
      if (still) {
        draw(0);
      } else if (!raf && visible && !document.hidden) {
        raf = requestAnimationFrame(loop);
      }
    };
    const stop = () => {
      cancelAnimationFrame(raf);
      raf = 0;
    };

    resize();
    start();

    const ro = new ResizeObserver(() => {
      resize();
      draw(performance.now());
    });
    ro.observe(canvas);

    // Pause when scrolled away.
    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) start();
      else stop();
    });
    io.observe(canvas);

    const onVisibility = () => (document.hidden ? stop() : start());
    document.addEventListener("visibilitychange", onVisibility);

    // Re-read colours when the theme or colour-vision mode changes.
    const mo = new MutationObserver(() => {
      palette = readPalette();
      draw(performance.now());
    });
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "data-cvd"] });

    const onPointer = (e: PointerEvent) => {
      const r = canvas.getBoundingClientRect();
      pointer.tx = Math.max(-1, Math.min(1, ((e.clientX - r.left) / r.width) * 2 - 1));
      pointer.ty = Math.max(-1, Math.min(1, ((e.clientY - r.top) / r.height) * 2 - 1));
    };
    const onLeave = () => {
      pointer.tx = 0;
      pointer.ty = 0;
    };
    if (!still) {
      canvas.addEventListener("pointermove", onPointer);
      canvas.addEventListener("pointerleave", onLeave);
    }

    return () => {
      stop();
      ro.disconnect();
      io.disconnect();
      mo.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      canvas.removeEventListener("pointermove", onPointer);
      canvas.removeEventListener("pointerleave", onLeave);
    };
  }, [still]);

  return <canvas ref={canvasRef} aria-hidden="true" className={`block h-full w-full ${className ?? ""}`} />;
}
