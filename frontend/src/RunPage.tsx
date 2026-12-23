import { useEffect, useState } from "react";
import type { Detail, Frame, Scores, Summary, World } from "./api";
import { METHOD_NAMES, call, count, percent, plain, useLive } from "./api";
import { STATUS } from "./Experiments";
import { Floor, Legend } from "./Floor";
import { LineChart } from "./LineChart";
import { Status } from "./Live";

const SCORE_ROWS: [string, string, (v: number) => string][] = [
  ["success", "Loads delivered", percent],
  ["heavy_lifts", "Heavy loads lifted together", (v) => v.toFixed(1)],
  ["coverage", "Floor explored", percent],
  ["steps", "Steps until finished", (v) => v.toFixed(0)],
  ["obstacle_hits", "Steps touching shelves or spills, per robot", (v) => v.toFixed(1)],
  ["robot_hits", "Steps touching other robots, per robot", (v) => v.toFixed(1)],
  ["person_hits", "Steps touching people, per robot", (v) => v.toFixed(2)],
  ["zone_steps", "Steps in keep-out areas, per robot", (v) => v.toFixed(1)],
  ["failed_robots", "Robots broken or flat at the end", (v) => v.toFixed(1)],
  ["energy", "Battery used, per robot", percent],
];

export function RunPage({ id }: { id: string }) {
  const { data: run, error, reload } = useLive<Detail>(`/experiments/${id}`);
  const [problem, setProblem] = useState("");
  if (!run) return error ? <p className="problem" role="alert">{error}</p> : <p>Loading the experiment…</p>;
  const x = run.experiment;
  const act = async (action: string) => {
    setProblem("");
    await call(`/experiments/${id}/${action}`, {}).catch((e) => setProblem(e.message));
    reload();
  };
  const points = (key: "best" | "mean" | "worst") => run.history.map((g) => ({ x: g.generation + 1, y: g[key] }));
  const one = run.history[0]?.candidates.length === 1;
  return (
    <>
      <div className="title">
        <h2>{x.name}</h2>
        <div className="actions">
          {["ready", "paused", "failed"].includes(run.status) && (
            <button className="main" onClick={() => act("start")}>{run.generation ? "Continue" : "Start"}</button>
          )}
          {run.status === "running" && <button onClick={() => act("pause")}>Pause</button>}
          {run.generation > 0 && <a className="button" href={`/api/experiments/${id}/export.csv`}>Download CSV</a>}
          {run.result && <button onClick={() => print()}>Print or save PDF</button>}
        </div>
      </div>
      <p>
        {METHOD_NAMES[x.method]} with {x.robots} robots in “{plain(x.scenario)}”, seed {x.seed}.{" "}
        {STATUS[run.status]}: generation {run.generation}
        {x.budget === null ? ` of ${x.generations}` : ""}, {count(run.steps)}
        {x.budget === null ? "" : ` of ${count(x.budget)}`} robot steps.
        {x.method === "evolution" && ` Population ${x.population}, mutation chance ${percent(x.mutation_prob)}, crossover chance ${percent(x.crossover_prob)}.`}
      </p>
      {(problem || error || run.error) && <p className="problem" role="alert">{problem || error || run.error}</p>}
      {run.history.length === 0
        ? <p>{run.status === "running" ? "Training the first generation. Results appear here when it finishes." : "Nothing to show until the first generation has been trained."}</p>
        : (
          <>
            <h3>Fitness by generation</h3>
            <LineChart xName="Generation" yName="Fitness" series={one
              ? [{ name: "Fitness", color: "#257de0", points: points("best") }]
              : [
                { name: "Best", color: "#257de0", points: points("best") },
                { name: "Average", color: "#f47230", points: points("mean") },
                { name: "Worst", color: "#00b894", points: points("worst") },
              ]} />
            <Replay run={run} />
            {run.result && <Result policy={run.result.policy} guarded={run.result.with_reflexes} />}
            <Generations run={run} onProblem={setProblem} />
          </>
        )}
    </>
  );
}

function Result({ policy, guarded }: { policy: Scores; guarded: Scores }) {
  const cell = (s: Scores, key: string, f: (v: number) => string) => {
    const v = s[key]!;
    return <td className="n"><b>{f(v.mean)}</b> <small>{f(v.low)} to {f(v.high)}</small></td>;
  };
  return (
    <>
      <h3>Final score on maps never used in training</h3>
      <div className="scroll">
        <table>
          <thead><tr><th>Average, with 95% interval</th><th className="n">Trained robots</th><th className="n">With safety reflexes</th></tr></thead>
          <tbody>{SCORE_ROWS.map(([key, name, f]) => <tr key={key}><td>{name}</td>{cell(policy, key, f)}{cell(guarded, key, f)}</tr>)}</tbody>
        </table>
      </div>
    </>
  );
}

function Replay({ run }: { run: Detail }) {
  const last = run.history.length;
  const [generation, setGeneration] = useState(last);
  const [seed, setSeed] = useState(0);
  const [film, setFilm] = useState<{ world: World; frames: Frame[]; generation: number }>();
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [state, setState] = useState("");

  useEffect(() => {
    let stale = false;
    const timer = setTimeout(async () => {
      setState("Preparing the replay…");
      try {
        const got = await call<{ world: World; frames: Frame[]; generation: number }>(
          `/experiments/${run.id}/replay?generation=${generation - 1}&seed=${seed}`);
        if (stale) return;
        setFilm(got); setT(0); setState("");
      } catch (e) { if (!stale) setState((e as Error).message); }
    }, 300);
    return () => { stale = true; clearTimeout(timer); };
  }, [run.id, generation, seed]);
  useEffect(() => {
    if (!playing || !film) return;
    const timer = setInterval(() => setT((v) => Math.min(v + 1, film.frames.length - 1)), 50);
    return () => clearInterval(timer);
  }, [playing, film]);

  const frame = film?.frames[Math.min(t, film.frames.length - 1)];
  const step = (by: number) => setGeneration((g) => Math.min(Math.max(g + by, 1), last));
  return (
    <>
      <h3>How the swarm changed</h3>
      <div className="split">
        <div>{film && frame ? <Floor world={film.world} frame={frame} /> : <div className="floor empty" />}<Legend /></div>
        <div className="side">
          <label className="slider">Generation {generation} of {last}
            <input type="range" min={1} max={last} value={generation} onChange={(e) => setGeneration(Number(e.target.value))} />
          </label>
          <div className="actions">
            <button onClick={() => step(-1)} disabled={generation === 1}>Earlier</button>
            <button onClick={() => step(1)} disabled={generation === last}>Later</button>
          </div>
          <label className="slider">Moment in the run
            <input type="range" min={0} max={(film?.frames.length ?? 1) - 1} value={t} onChange={(e) => { setPlaying(false); setT(Number(e.target.value)); }} />
          </label>
          <div className="actions">
            <button className="main" onClick={() => {
              if (film && t >= film.frames.length - 1) setT(0);
              setPlaying(!playing || (!!film && t >= film.frames.length - 1));
            }}>{playing && film && t < film.frames.length - 1 ? "Pause" : "Play"}</button>
            <button onClick={() => setSeed(seed + 1)}>Try another map</button>
          </div>
          {state && <p role="status">{state}</p>}
          {film && frame && <Status world={film.world} frame={frame} />}
        </div>
      </div>
    </>
  );
}

function Generations({ run, onProblem }: { run: Detail; onProblem: (m: string) => void }) {
  const restore = (generation: number) =>
    call<Summary>(`/experiments/${run.id}/restore`, { generation })
      .then((made) => { location.hash = `experiments/${made.id}`; })
      .catch((e) => onProblem(e.message));
  return (
    <details>
      <summary>Every generation and candidate</summary>
      <div className="scroll">
        <table>
          <thead><tr><th>Generation</th><th>Candidate</th><th>Origin</th><th className="n">Fitness</th><th className="n">Delivered</th><th className="n">Explored</th><th className="n">Collision rate</th><th /></tr></thead>
          <tbody>
            {[...run.history].reverse().slice(0, 50).flatMap((g) => g.candidates.map((c, i) => (
              <tr key={`${g.generation}-${c.slot}`} className={i ? undefined : "first"}>
                <td>{i ? "" : g.generation + 1}</td>
                <td>{c.slot + 1}</td>
                <td>
                  {c.kind === "founder" ? "Starting network" : c.kind === "elite" ? `Kept from ${c.parents[0]! + 1}`
                    : c.kind === "continued" ? "Kept training" : `Child of ${c.parents.map((p) => p + 1).join(" and ")}`}
                  {c.mutated ? ", mutated" : ""}
                </td>
                <td className="n">{c.fitness.toFixed(3)}</td><td className="n">{percent(c.success)}</td>
                <td className="n">{percent(c.coverage)}</td><td className="n">{percent(c.collisions)}</td>
                <td>{i === 0 && <button onClick={() => restore(g.generation)}>Branch from here</button>}</td>
              </tr>
            )))}
          </tbody>
        </table>
      </div>
      {run.history.length > 50 && <p>Showing the latest 50 generations. The CSV has all of them.</p>}
    </details>
  );
}
