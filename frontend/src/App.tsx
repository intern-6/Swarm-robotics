import { useEffect, useState } from "react";
import { Compare } from "./Compare";
import { Experiments } from "./Experiments";
import { Live } from "./Live";
import { RunPage } from "./RunPage";

const PAGES = [["live", "Live floor"], ["experiments", "Experiments"], ["compare", "Compare"]] as const;

export function App() {
  const [route, setRoute] = useState(location.hash.slice(1) || "live");
  useEffect(() => {
    const follow = () => setRoute(location.hash.slice(1) || "live");
    window.addEventListener("hashchange", follow);
    return () => window.removeEventListener("hashchange", follow);
  }, []);
  const [page, id] = route.split("/");
  return (
    <>
      <header>
        <h1>Swarm Lab</h1>
        <nav aria-label="Pages">
          {PAGES.map(([key, name]) => (
            <a key={key} href={`#${key}`} aria-current={page === key ? "page" : undefined}>{name}</a>
          ))}
        </nav>
      </header>
      <main>
        {page === "experiments" ? (id ? <RunPage key={id} id={id} /> : <Experiments />)
          : page === "compare" ? <Compare /> : <Live />}
      </main>
    </>
  );
}
