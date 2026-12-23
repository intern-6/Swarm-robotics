import { useState } from "react";
import type { FormEvent } from "react";
import type { Summary } from "./api";
import { METHOD_NAMES, call, count, percent, plain, useLive } from "./api";

export const STATUS: Record<Summary["status"], string> = {
  ready: "Not started", running: "Running", pausing: "Pausing after this generation",
  paused: "Paused", finished: "Finished", failed: "Stopped by an error",
};

const NUMBERS = [
  ["robots", "Robots", 10, 2, 100, 1], ["generations", "Generations", 20, 1, 5000, 1],
  ["population", "Population", 8, 1, 32, 1], ["elites", "Elites kept unchanged", 1, 0, 31, 1],
  ["updates", "Training rounds per generation", 5, 1, 100, 1],
  ["crossover_prob", "Crossover chance", 0.3, 0, 1, 0.05], ["mutation_prob", "Mutation chance", 0.5, 0, 1, 0.05],
  ["mutation_rate", "Share of weights mutated", 0.1, 0, 1, 0.01], ["seed", "Random seed", 0, 0, 30, 1],
] as const;
const WEIGHTS = [
  ["success", "Loads delivered", 1], ["cooperation", "Heavy loads lifted together", 0.2],
  ["coverage", "Floor explored", 0.1], ["collisions", "Collisions (subtracted)", 0.5],
] as const;

export function Experiments() {
  const { data, error } = useLive<Summary[]>("/experiments");
  return (
    <>
      <div className="title"><h2>Experiments</h2></div>
      {error && <p className="problem" role="alert">{error}</p>}
      {data?.length === 0 && <p>No experiments yet. Set one up below, or run the overnight suite from the README.</p>}
      {!!data?.length && (
        <div className="scroll">
          <table>
            <thead><tr><th>Name</th><th>Method</th><th>Situation</th><th>Status</th><th className="n">Generation</th><th className="n">Robot steps</th><th className="n">Delivered on unseen maps</th></tr></thead>
            <tbody>
              {data.map((e) => (
                <tr key={e.id}>
                  <td><a href={`#experiments/${e.id}`}>{e.experiment.name}</a></td>
                  <td>{METHOD_NAMES[e.experiment.method]}</td>
                  <td>{plain(e.experiment.scenario)}</td>
                  <td>{STATUS[e.status]}</td>
                  <td className="n">{e.generation}</td>
                  <td className="n">{count(e.steps)}</td>
                  <td className="n">{e.result ? percent(e.result.policy.success!.mean) : "Not scored yet"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <NewExperiment />
    </>
  );
}

function NewExperiment() {
  const scenarios = useLive<string[]>("/scenarios", 60000).data ?? ["everything"];
  const [problem, setProblem] = useState("");
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const body: Record<string, unknown> = {
      name: form.get("name"), method: form.get("method"), scenario: form.get("scenario"),
      fitness: Object.fromEntries(WEIGHTS.map(([k]) => [k, Number(form.get(`fitness_${k}`))])),
    };
    for (const [key] of NUMBERS) body[key] = Number(form.get(key));
    try {
      const made = await call<Summary>("/experiments", body);
      await call(`/experiments/${made.id}/start`, {}).catch(() => undefined); // it can be started from its page
      location.hash = `experiments/${made.id}`;
    } catch (error) {
      setProblem((error as Error).message);
    }
  };
  return (
    <form className="new" onSubmit={submit}>
      <h3>New experiment</h3>
      <div className="fields wide">
        <label>Name<input name="name" required maxLength={60} defaultValue="Evolution trial" /></label>
        <label>Method
          <select name="method">{Object.entries(METHOD_NAMES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
        </label>
        <label>Situation
          <select name="scenario" key={scenarios.length} defaultValue="everything">
            {scenarios.map((s) => <option key={s} value={s}>{plain(s)}</option>)}
          </select>
        </label>
        {NUMBERS.map(([key, name, value, min, max, step]) => (
          <label key={key}>{name}<input type="number" name={key} defaultValue={value} min={min} max={max} step={step} required /></label>
        ))}
      </div>
      <fieldset>
        <legend>What counts as fit</legend>
        <div className="fields wide">
          {WEIGHTS.map(([key, name, value]) => (
            <label key={key}>{name}<input type="number" name={`fitness_${key}`} defaultValue={value} min={0} max={10} step={0.05} required /></label>
          ))}
        </div>
      </fieldset>
      {problem && <p className="problem" role="alert">{problem}</p>}
      <button className="main">Create and start</button>
    </form>
  );
}
