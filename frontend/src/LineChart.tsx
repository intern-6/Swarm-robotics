import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";

export interface Series { name: string; color: string; points: { x: number; y: number }[] }

const H = 260;
const PAD = { left: 44, right: 118, top: 12, bottom: 34 };

function ticks(low: number, high: number, n: number) {
  const rough = (high - low) / n || 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((k) => k * power).find((s) => s >= rough)!;
  const out = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step / 1e6; v += step) out.push(Number(v.toPrecision(6)));
  return out;
}

export function LineChart({ series, xName, yName, format = (v) => v.toFixed(2), formatX = String }: {
  series: Series[]; xName: string; yName: string;
  format?: (v: number) => string; formatX?: (v: number) => string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  const [at, setAt] = useState<number | null>(null);
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => setWidth(Math.max(e!.contentRect.width, 280)));
    watch.observe(box.current!);
    return () => watch.disconnect();
  }, []);

  const all = series.flatMap((s) => s.points);
  if (!all.length) return <div ref={box} />;
  const xs = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
  const [x0, x1] = [xs[0]!, xs.at(-1)!];
  const yTicks = ticks(Math.min(0, ...all.map((p) => p.y)), Math.max(...all.map((p) => p.y), 0.01), 4);
  const [y0, y1] = [Math.min(yTicks[0]!, ...all.map((p) => p.y)), Math.max(yTicks.at(-1)!, ...all.map((p) => p.y))];
  const X = (x: number) => PAD.left + ((x - x0) / (x1 - x0 || 1)) * (width - PAD.left - PAD.right);
  const Y = (y: number) => H - PAD.bottom - ((y - y0) / (y1 - y0 || 1)) * (H - PAD.top - PAD.bottom);
  const near = (s: Series, x: number) =>
    s.points.reduce<{ x: number; y: number } | undefined>((b, p) => (!b || Math.abs(p.x - x) < Math.abs(b.x - x) ? p : b), undefined);

  // End labels, nudged apart so they never overlap.
  const ends = series.filter((s) => s.points.length).map((s) => ({ s, y: Y(s.points.at(-1)!.y) })).sort((a, b) => a.y - b.y);
  ends.forEach((e, i) => { if (i) e.y = Math.max(e.y, ends[i - 1]!.y + 15); });

  const hover = at === null ? null : xs[Math.min(at, xs.length - 1)]!;
  const key = (e: KeyboardEvent) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!step) return;
    e.preventDefault();
    setAt((a) => Math.min(Math.max((a ?? xs.length - 1) + step, 0), xs.length - 1));
  };
  return (
    <div className="chart" ref={box}>
      <svg width={width} height={H} tabIndex={0} role="img" aria-label={`${yName} by ${xName}. Use the arrow keys to read values.`}
        onKeyDown={key} onBlur={() => setAt(null)} onPointerLeave={() => setAt(null)}
        onPointerMove={(e) => {
          const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
          let best = 0;
          xs.forEach((v, i) => { if (Math.abs(X(v) - x) < Math.abs(X(xs[best]!) - x)) best = i; });
          setAt(best);
        }}>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={PAD.left} x2={width - PAD.right} y1={Y(t)} y2={Y(t)} className={t === 0 ? "axis" : "grid"} />
            <text x={PAD.left - 8} y={Y(t)} dy="0.32em" textAnchor="end">{format(t)}</text>
          </g>
        ))}
        {(xs.length > 1 ? ticks(x0, x1, Math.max(2, Math.floor(width / 130))).filter(Number.isInteger) : [x0]).map((t) => (
          <text key={t} x={X(t)} y={H - PAD.bottom + 16} textAnchor="middle">{formatX(t)}</text>
        ))}
        <text x={(PAD.left + width - PAD.right) / 2} y={H - 3} textAnchor="middle">{xName}</text>
        {hover !== null && <line x1={X(hover)} x2={X(hover)} y1={PAD.top} y2={H - PAD.bottom} className="axis" />}
        {series.map((s) => (
          <g key={s.name}>
            <polyline points={s.points.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" />
            {(s.points.length === 1 ? s.points : hover !== null ? [near(s, hover)!] : []).map((p) => p && (
              <circle key={p.x} cx={X(p.x)} cy={Y(p.y)} r={4} fill={s.color} stroke="#f7f9fa" strokeWidth={2} />
            ))}
          </g>
        ))}
        {ends.map(({ s, y }) => <text key={s.name} className="end" x={width - PAD.right + 8} y={y} dy="0.32em">{s.name}</text>)}
      </svg>
      {hover !== null && (
        <div className="tip" style={X(hover) > width / 2 ? { right: width - X(hover) + 12 } : { left: X(hover) + 12 }}>
          <span>{xName} {formatX(hover)}</span>
          {series.map((s) => {
            const p = near(s, hover);
            return p && <div key={s.name}><i style={{ background: s.color }} /><b>{format(p.y)}</b> {s.name}</div>;
          })}
        </div>
      )}
      {series.length > 1 && (
        <ul className="legend">{series.map((s) => <li key={s.name}><i className="line" style={{ background: s.color }} />{s.name}</li>)}</ul>
      )}
    </div>
  );
}
