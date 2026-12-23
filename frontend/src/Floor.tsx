import { useEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";
import type { Frame, World } from "./api";
import { percent } from "./api";

const INK = "#18242f";
const ROBOT = "#257de0";
const LIGHT = "#00b894";
const HEAVY = "#f47230";
const TAPE = "#f2a600";
const LANE = "#a9b5bd";
const FAULT = "#dc3c3d";
const TRAIL = 40;

interface View { zoom: number; x: number; y: number }
const HOME: View = { zoom: 1, x: 0, y: 0 };

function draw(
  c: CanvasRenderingContext2D, px: number, world: World, frame: Frame,
  trails: number[][][], view: View, selected: number | null, showTrails: boolean,
) {
  const s = (px / world.size) * view.zoom;
  const X = (x: number) => x * s + view.x;
  const Y = (y: number) => px * view.zoom - y * s + view.y; // y points up on the floor
  const disc = (x: number, y: number, r: number) => {
    c.beginPath();
    c.arc(X(x), Y(y), Math.max(r * s, 1), 0, 7);
  };
  c.clearRect(0, 0, px, px);
  c.fillStyle = "#dfe4e7";
  c.fillRect(X(0), Y(world.size), world.size * s, world.size * s);

  // Slab joints every metre, which double as a scale.
  c.strokeStyle = "#cfd6da";
  c.lineWidth = 1;
  c.beginPath();
  for (let m = 1; m < world.size; m++) {
    c.moveTo(X(m), Y(0)); c.lineTo(X(m), Y(world.size));
    c.moveTo(X(0), Y(m)); c.lineTo(X(world.size), Y(m));
  }
  c.stroke();

  // One-way lanes: a painted line with an arrow every metre.
  c.strokeStyle = LANE;
  c.fillStyle = LANE;
  c.lineWidth = Math.max(0.02 * s, 1);
  for (const l of world.lanes) {
    const length = Math.hypot(l.x2 - l.x1, l.y2 - l.y1);
    const [ux, uy] = [(l.x2 - l.x1) / length, (l.y2 - l.y1) / length];
    c.beginPath();
    c.moveTo(X(l.x1), Y(l.y1)); c.lineTo(X(l.x2), Y(l.y2));
    c.stroke();
    for (let d = 0.75; d < length; d++) {
      const [x, y] = [l.x1 + ux * d, l.y1 + uy * d];
      c.beginPath();
      c.moveTo(X(x + ux * 0.09), Y(y + uy * 0.09));
      c.lineTo(X(x - ux * 0.05 - uy * 0.07), Y(y - uy * 0.05 + ux * 0.07));
      c.lineTo(X(x - ux * 0.05 + uy * 0.07), Y(y - uy * 0.05 - ux * 0.07));
      c.fill();
    }
  }

  // Dock, marked out in floor tape.
  disc(world.nest.x, world.nest.y, world.nest.r);
  c.fillStyle = "#eef1f2";
  c.fill();
  c.strokeStyle = TAPE;
  c.lineWidth = 0.05 * s;
  c.setLineDash([0.16 * s, 0.09 * s]);
  c.stroke();
  c.setLineDash([]);
  c.fillStyle = INK;
  c.font = `600 ${0.17 * s}px Bahnschrift, "DIN Alternate", sans-serif`;
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillText("Dock", X(world.nest.x), Y(world.nest.y));

  for (const z of world.zones) {
    const [x, y, w, h] = [X(z.x - z.w), Y(z.y + z.h), 2 * z.w * s, 2 * z.h * s];
    c.save();
    c.beginPath(); c.rect(x, y, w, h); c.clip();
    c.strokeStyle = TAPE;
    c.lineWidth = 0.05 * s;
    c.beginPath();
    for (let d = -h; d < w; d += 0.14 * s) { c.moveTo(x + d, y + h); c.lineTo(x + d + h, y); }
    c.stroke();
    c.restore();
    c.strokeRect(x, y, w, h);
  }
  c.fillStyle = "#5b6b78";
  for (const b of world.shelves) c.fillRect(X(b.x - b.w), Y(b.y + b.h), 2 * b.w * s, 2 * b.h * s);
  c.strokeStyle = "#8595a1";
  c.lineWidth = 1;
  c.beginPath();
  for (const b of world.shelves) { // shelf bays
    const along = b.h > b.w;
    const length = along ? b.h : b.w;
    for (let d = -length + 0.3; d < length - 0.05; d += 0.3) {
      if (along) { c.moveTo(X(b.x - b.w), Y(b.y + d)); c.lineTo(X(b.x + b.w), Y(b.y + d)); }
      else { c.moveTo(X(b.x + d), Y(b.y - b.h)); c.lineTo(X(b.x + d), Y(b.y + b.h)); }
    }
  }
  c.stroke();
  c.fillStyle = "#5b6b78";
  for (const p of world.pillars) { disc(p.x, p.y, p.r); c.fill(); }

  if (showTrails) {
    c.lineWidth = Math.max(0.025 * s, 1);
    trails.forEach((trail, i) => {
      c.strokeStyle = ROBOT;
      c.globalAlpha = selected === i ? 0.8 : 0.22;
      c.beginPath();
      trail.forEach(([x, y], k) => (k ? c.lineTo(X(x!), Y(y!)) : c.moveTo(X(x!), Y(y!))));
      c.stroke();
    });
    c.globalAlpha = 1;
  }

  for (const it of frame.items) {
    const half = it.kind === "heavy" ? 0.1 : 0.06;
    c.fillStyle = it.kind === "light" ? LIGHT : HEAVY;
    c.fillRect(X(it.x - half), Y(it.y + (it.kind === "half" ? 0 : half)), 2 * half * s, (it.kind === "half" ? half : 2 * half) * s);
    if (it.kind === "heavy") {
      c.fillStyle = "#fff";
      c.font = `700 ${0.15 * s}px Bahnschrift, sans-serif`;
      c.fillText("2", X(it.x), Y(it.y) + 0.01 * s);
    }
  }
  for (const m of frame.movers) {
    disc(m.x, m.y, m.r);
    if (m.kind === "person") {
      c.fillStyle = "#6a4ce2"; c.fill();
      disc(m.x, m.y, m.r * 0.5); c.fillStyle = "#fff"; c.fill();
    } else {
      c.fillStyle = "#8b6f4e"; c.fill();
    }
  }

  const chosen = selected === null ? undefined : frame.robots[selected];
  if (chosen?.next) {
    c.strokeStyle = INK;
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(X(chosen.x), Y(chosen.y)); c.lineTo(X(chosen.next[0]), Y(chosen.next[1]));
    c.stroke();
    disc(chosen.next[0], chosen.next[1], 0.05);
    c.stroke();
  }

  const r = world.robot_radius;
  frame.robots.forEach((b, i) => {
    const dead = b.broken || b.battery <= 0;
    if (b.cluster >= 0) {
      disc(b.x, b.y, r * 1.9); c.fillStyle = "rgba(37,125,224,.13)"; c.fill();
    }
    disc(b.x, b.y, r);
    c.fillStyle = dead ? "#8d989f" : ROBOT;
    c.fill();
    if (b.bump && !dead) { c.strokeStyle = FAULT; c.lineWidth = 0.03 * s; c.stroke(); }
    if (selected === i) { disc(b.x, b.y, r * 1.6); c.strokeStyle = INK; c.lineWidth = 2; c.stroke(); }
    if (dead) {
      c.strokeStyle = "#fff"; c.lineWidth = 0.03 * s;
      const k = r * 0.45;
      c.beginPath();
      c.moveTo(X(b.x - k), Y(b.y - k)); c.lineTo(X(b.x + k), Y(b.y + k));
      c.moveTo(X(b.x - k), Y(b.y + k)); c.lineTo(X(b.x + k), Y(b.y - k));
      c.stroke();
      return;
    }
    c.save();
    c.translate(X(b.x), Y(b.y));
    c.rotate(-b.h);
    c.fillStyle = "#fff";
    c.beginPath(); c.moveTo(0.75 * r * s, 0); c.lineTo(0, 0.45 * r * s); c.lineTo(0, -0.45 * r * s); c.fill();
    if (b.load !== "none") {
      c.fillStyle = b.load === "light" ? LIGHT : HEAVY;
      c.fillRect(-0.95 * r * s, -0.5 * r * s, 0.8 * r * s, r * s);
      c.strokeStyle = "#fff"; c.lineWidth = 1; c.strokeRect(-0.95 * r * s, -0.5 * r * s, 0.8 * r * s, r * s);
    }
    c.restore();
  });
}

export function Floor({ world, frame, trailsOn = true }: { world: World; frame: Frame; trailsOn?: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const trails = useRef<number[][][]>([]);
  const last = useRef<{ world: World; t: number } | null>(null);
  const drag = useRef<{ x: number; y: number; view: View; moved: boolean } | null>(null);
  const [view, setView] = useState(HOME);
  const [selected, setSelected] = useState<number | null>(null);
  const [px, setPx] = useState(600);

  useEffect(() => { setView(HOME); setSelected(null); }, [world]);
  useEffect(() => {
    const el = canvas.current!;
    const watch = new ResizeObserver(([e]) => setPx(Math.max(e!.contentRect.width, 100)));
    watch.observe(el);
    // Added by hand because React's wheel listener cannot stop the page scrolling.
    const wheel = (e: WheelEvent) => {
      if (!e.ctrlKey) return;
      e.preventDefault();
      zoomAt(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.offsetX, e.offsetY);
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => { watch.disconnect(); el.removeEventListener("wheel", wheel); };
  }, []);

  const zoomAt = (by: number, x: number, y: number) =>
    setView((v) => {
      const zoom = Math.min(Math.max(v.zoom * by, 1), 8);
      const k = zoom / v.zoom;
      return zoom === 1 ? HOME : { zoom, x: x - (x - v.x) * k, y: y - (y - v.y) * k };
    });

  useEffect(() => {
    const before = last.current;
    if (!before || before.world !== world || frame.t < before.t || frame.t > before.t + 20) {
      trails.current = frame.robots.map(() => []);
    }
    if (!before || before.t !== frame.t || before.world !== world) {
      frame.robots.forEach((r, i) => {
        const trail = (trails.current[i] ??= []);
        trail.push([r.x, r.y]);
        if (trail.length > TRAIL) trail.shift();
      });
    }
    last.current = { world, t: frame.t };
    const el = canvas.current!;
    const ratio = window.devicePixelRatio || 1;
    if (el.width !== Math.round(px * ratio)) el.width = el.height = Math.round(px * ratio);
    const c = el.getContext("2d")!;
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    draw(c, px, world, frame, trails.current, view, selected, trailsOn);
  }, [world, frame, view, selected, px, trailsOn]);

  const release = (e: PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.moved) return;
    const s = (px / world.size) * view.zoom;
    const x = (e.nativeEvent.offsetX - view.x) / s;
    const y = (px * view.zoom - (e.nativeEvent.offsetY - view.y)) / s;
    const gaps = frame.robots.map((r) => Math.hypot(r.x - x, r.y - y));
    const nearest = gaps.indexOf(Math.min(...gaps));
    setSelected(gaps[nearest]! < 0.3 ? nearest : null);
  };
  const robot = selected === null ? undefined : frame.robots[selected];

  return (
    <div className="floor">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`Warehouse floor with ${frame.robots.length} robots, ${frame.items.length} loads waiting`}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, view, moved: false };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d) return;
          const [dx, dy] = [e.clientX - d.x, e.clientY - d.y];
          if (Math.hypot(dx, dy) > 4) d.moved = true;
          if (d.moved && d.view.zoom > 1) setView({ zoom: d.view.zoom, x: d.view.x + dx, y: d.view.y + dy });
        }}
        onPointerUp={release}
      />
      <div className="floor-tools">
        <button onClick={() => zoomAt(1.5, px / 2, px / 2)} aria-label="Zoom in">+</button>
        <button onClick={() => zoomAt(1 / 1.5, px / 2, px / 2)} aria-label="Zoom out">−</button>
      </div>
      {robot && (
        <p className="robot-note">
          <b>Robot {selected! + 1}</b>{" "}
          {robot.broken ? "has broken down" : robot.battery <= 0 ? "has a flat battery"
            : robot.load === "light" ? "is carrying a light load" : robot.load === "half" ? "is carrying half a heavy load" : "is searching"}
          , battery {percent(robot.battery)}
        </p>
      )}
    </div>
  );
}

export function Legend() {
  return (
    <ul className="legend">
      <li><i style={{ background: ROBOT, borderRadius: "50%" }} />Robot</li>
      <li><i style={{ background: "#8d989f", borderRadius: "50%" }} />Broken or flat</li>
      <li><i style={{ background: LIGHT }} />Light load</li>
      <li><i style={{ background: HEAVY }} />Heavy load, needs two</li>
      <li><i style={{ background: "#6a4ce2", borderRadius: "50%" }} />Person</li>
      <li><i style={{ background: "#8b6f4e", borderRadius: "50%" }} />Spill</li>
      <li><i className="tape" />Keep out</li>
      <li><span aria-hidden>➤</span> One-way lane</li>
    </ul>
  );
}
