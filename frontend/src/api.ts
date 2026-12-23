import { useEffect, useState } from "react";

export interface Box { x: number; y: number; w: number; h: number }
export interface World {
  size: number;
  robot_radius: number;
  max_steps: number;
  step_seconds: number;
  resources: number;
  nest: { x: number; y: number; r: number };
  lanes: { x1: number; y1: number; x2: number; y2: number }[];
  shelves: Box[];
  zones: Box[];
  pillars: { x: number; y: number; r: number }[];
}
export interface Robot {
  x: number; y: number; h: number;
  battery: number;
  load: "none" | "light" | "half";
  broken: boolean;
  bump: boolean;
  cluster: number;
  next: [number, number] | null;
}
export interface Frame {
  t: number;
  robots: Robot[];
  items: { x: number; y: number; kind: "light" | "heavy" | "half" }[];
  movers: { x: number; y: number; r: number; kind: "person" | "spill" }[];
  delivered: number;
  coverage: number;
  behaviour: { name: string; clusters: number; in_clusters: number };
  lifted: boolean;
  done: boolean;
}
export interface Candidate {
  slot: number; kind: string; parents: number[]; mutated: boolean;
  fitness: number; success: number; cooperation: number; coverage: number;
  collisions: number; steps: number;
}
export interface Generation {
  generation: number; best: number; mean: number; worst: number; candidates: Candidate[];
}
export interface Interval { mean: number; low: number; high: number }
export type Scores = Record<string, Interval>;
export interface Experiment {
  name: string; method: string; scenario: string; robots: number; seed: number;
  generations: number; budget: number | null; population: number;
  elites: number; crossover_prob: number; mutation_prob: number; mutation_rate: number;
  fitness: Record<string, number>;
}
export interface Summary {
  id: string;
  status: "ready" | "running" | "pausing" | "paused" | "finished" | "failed";
  error: string | null;
  experiment: Experiment;
  generation: number;
  steps: number;
  best: number[];
  result: { steps: number; generations: number; policy: Scores; with_reflexes: Scores } | null;
}
export interface Detail extends Summary { history: Generation[] }

export const METHOD_NAMES: Record<string, string> = {
  evolution: "Evolution + RL",
  rl_population: "RL, best of several",
  rl_single: "RL, one long run",
};
export const plain = (name: string) => {
  const words = name.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
};
export const percent = (v: number) => `${Math.round(v * 100)}%`;
export const count = (v: number) =>
  v >= 1e6 ? `${(v / 1e6).toFixed(1)} million` : Math.round(v).toLocaleString("en");

export async function call<T>(path: string, body?: unknown): Promise<T> {
  const init = body === undefined
    ? undefined
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new Error("Swarm Lab's server is not responding. Check that it is still running.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof data?.detail === "string" ? data.detail : `Request failed (${response.status})`);
  }
  return data as T;
}

/** Loads a path and keeps it fresh. Holds the last data while reloading. */
export function useLive<T>(path: string, every = 3000) {
  const [state, setState] = useState<{ path: string; data?: T; error?: string }>({ path });
  const [turn, setTurn] = useState(0);
  useEffect(() => {
    let stopped = false;
    let timer = 0;
    const load = async () => {
      try {
        const data = await call<T>(path);
        if (!stopped) setState({ path, data });
      } catch (e) {
        if (!stopped) setState((s) => ({ path, data: s.path === path ? s.data : undefined, error: (e as Error).message }));
      }
      if (!stopped) timer = window.setTimeout(load, every);
    };
    load();
    return () => { stopped = true; clearTimeout(timer); };
  }, [path, every, turn]);
  const current = state.path === path ? state : { path };
  return { data: (current as typeof state).data, error: (current as typeof state).error, reload: () => setTurn((t) => t + 1) };
}
