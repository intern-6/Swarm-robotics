import type { Summary } from "./api";
import { METHOD_NAMES, count, percent, plain, useLive } from "./api";

const COLORS: Record<string, string> = { evolution: "#257de0", rl_population: "#f47230", rl_single: "#00b894" };
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

/** Finished experiments, grouped so that only like is compared with like. */
export function Compare() {
  const { data, error } = useLive<Summary[]>("/experiments", 5000);
  const done = (data ?? []).filter((e) => e.result);
  const groups = Map.groupBy(done, (e) =>
    `${plain(e.experiment.scenario)}, ${e.experiment.robots} robots, ${e.experiment.budget ? `${count(e.experiment.budget)} robot steps` : `${e.experiment.generations} generations`}`);
  return (
    <>
      <div className="title"><h2>Compare methods</h2></div>
      {error && <p className="problem" role="alert">{error}</p>}
      {data && !done.length && <p>Comparisons appear here once experiments finish. The overnight suite in the README runs every method on the same step budget.</p>}
      {[...groups].map(([name, runs]) => {
        const methods = Object.keys(METHOD_NAMES).filter((m) => runs.some((r) => r.experiment.method === m));
        return (
          <section key={name}>
            <h3>{name}</h3>
            <p>Loads delivered on unseen maps. Each dot is one training seed and the bar marks their average.</p>
            <div className="strips">
              {methods.map((m) => {
                const mine = runs.filter((r) => r.experiment.method === m);
                const values = mine.map((r) => r.result!.policy.success!.mean);
                return (
                  <div className="strip" key={m}>
                    <span>{METHOD_NAMES[m]}</span>
                    <div className="track">
                      <i className="mean" style={{ left: percent(mean(values)) }} />
                      {mine.map((r, i) => (
                        <a key={r.id} href={`#experiments/${r.id}`} style={{ left: `${values[i]! * 100}%` }}
                          title={`${percent(values[i]!)}, ${r.experiment.name}`} aria-label={`${r.experiment.name}: ${percent(values[i]!)}`}>
                          <i style={{ background: COLORS[m] }} />
                        </a>
                      ))}
                    </div>
                    <b>{percent(mean(values))}</b>
                  </div>
                );
              })}
              <div className="strip scale" aria-hidden><span /><div className="track"><small>0%</small><small>50%</small><small>100%</small></div><b /></div>
            </div>
            {methods.some((m) => runs.filter((r) => r.experiment.method === m).length < 5) && (
              <p className="note">Fewer than 5 seeds for at least one method, so differences here could be luck.</p>
            )}
          </section>
        );
      })}
    </>
  );
}
