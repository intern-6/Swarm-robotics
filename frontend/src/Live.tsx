import { useEffect, useRef, useState } from "react";
import type { Frame, Summary, World } from "./api";
import { percent, plain, useLive } from "./api";
import { Floor, Legend } from "./Floor";

interface Settings { scenario: string; robots: number; agent: string; reflexes: boolean; seed: number }
const START: Settings = { scenario: "warehouse", robots: 10, agent: "lanes", reflexes: true, seed: 0 };

export function Live() {
  const scenarios = useLive<string[]>("/scenarios", 60000).data ?? [START.scenario];
  const trained = (useLive<Summary[]>("/experiments", 10000).data ?? []).filter((e) => e.generation > 0);
  const [settings, setSettings] = useState(START);
  const [world, setWorld] = useState<World>();
  const [frame, setFrame] = useState<Frame>();
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [trails, setTrails] = useState(true);
  const [problem, setProblem] = useState("");
  const socket = useRef<WebSocket | null>(null);
  const latest = useRef({ settings, playing, speed });
  latest.current = { settings, playing, speed };

  useEffect(() => {
    let closed = false;
    let timer = 0;
    const connect = () => {
      const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live`);
      socket.current = ws;
      ws.onopen = () => {
        const { settings, playing, speed } = latest.current;
        setProblem("");
        ws.send(JSON.stringify({ ...settings, playing, speed }));
      };
      ws.onmessage = (e) => {
        const m = JSON.parse(e.data);
        if (m.type === "world") { setWorld(m.world); setFrame(undefined); setProblem(""); }
        else if (m.type === "frame") setFrame(m.frame);
        else setProblem(m.message);
      };
      ws.onclose = () => {
        if (closed) return;
        setProblem("Lost the connection to Swarm Lab's server. Trying again.");
        timer = window.setTimeout(connect, 2000);
      };
    };
    connect();
    return () => { closed = true; clearTimeout(timer); socket.current?.close(); };
  }, []);

  const send = (message: object) => {
    if (socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify(message));
  };
  const change = (part: Partial<Settings>) => {
    setSettings({ ...settings, ...part });
    send(part);
  };

  return (
    <div className="split">
      <section aria-label="Live floor">
        {world && frame ? <Floor world={world} frame={frame} trailsOn={trails} /> : <div className="floor empty" />}
        <Legend />
      </section>
      <section className="side">
        {problem && <p className="problem" role="alert">{problem}</p>}
        <form className="fields" onSubmit={(e) => e.preventDefault()}>
          <label>Situation
            <select value={settings.scenario} onChange={(e) => change({ scenario: e.target.value })}>
              {scenarios.map((s) => <option key={s} value={s}>{plain(s)}</option>)}
            </select>
          </label>
          <label>Who is driving
            <select value={settings.agent} onChange={(e) => change({ agent: e.target.value })}>
              <option value="random">Random movement</option>
              <option value="lanes">Lane-following rules</option>
              <option value="hand-written">Roaming rules</option>
              {trained.map((e) => <option key={e.id} value={e.id}>{e.experiment.name}, generation {e.generation}</option>)}
            </select>
          </label>
          <label>Robots
            <input type="number" min={2} max={100} value={settings.robots}
              onChange={(e) => {
                const robots = Number(e.target.value);
                if (robots >= 2 && robots <= 100) change({ robots });
                else setSettings({ ...settings, robots });
              }} />
          </label>
          <label>Map number
            <input type="number" min={0} value={settings.seed}
              onChange={(e) => change({ seed: Math.max(0, Math.floor(Number(e.target.value))) })} />
          </label>
          <label className="check">
            <input type="checkbox" checked={settings.reflexes} onChange={(e) => change({ reflexes: e.target.checked })} />
            Safety reflexes
          </label>
          <label className="check">
            <input type="checkbox" checked={trails} onChange={(e) => setTrails(e.target.checked)} />
            Show trails
          </label>
        </form>
        <div className="actions">
          <button className="main" onClick={() => { setPlaying(!playing); send({ playing: !playing }); }}>
            {playing ? "Pause" : "Play"}
          </button>
          <button onClick={() => send({ reset: true })}>Restart</button>
          <label className="speed">Speed
            <select value={speed} onChange={(e) => { const v = Number(e.target.value); setSpeed(v); send({ speed: v }); }}>
              {[0.5, 1, 2, 4, 8].map((v) => <option key={v} value={v}>{v}×</option>)}
            </select>
          </label>
        </div>
        {world && frame && <Status world={world} frame={frame} />}
      </section>
    </div>
  );
}

export function Status({ world, frame }: { world: World; frame: Frame }) {
  const down = frame.robots.filter((r) => r.broken || r.battery <= 0).length;
  const clusters = frame.behaviour.clusters;
  return (
    <dl className="status">
      <div><dt>Delivered</dt><dd>{frame.delivered} of {world.resources}</dd></div>
      <div className="bar" aria-hidden><i style={{ width: percent(frame.delivered / world.resources) }} /></div>
      <div><dt>Time</dt><dd>{Math.round(frame.t * world.step_seconds)} of {Math.round(world.max_steps * world.step_seconds)} s{frame.done ? ", finished" : ""}</dd></div>
      <div><dt>Floor explored</dt><dd>{percent(frame.coverage)}</dd></div>
      <div><dt>Robots working</dt><dd>{frame.robots.length - down} of {frame.robots.length}</dd></div>
      <div><dt>Swarm shape</dt><dd>{plain(frame.behaviour.name)}, {clusters} {clusters === 1 ? "cluster" : "clusters"}</dd></div>
    </dl>
  );
}
