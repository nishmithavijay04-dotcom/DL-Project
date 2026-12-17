import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { AudioLines, Gauge, Headphones, History as HistoryIcon, LayoutDashboard, Plus, Radar, TriangleAlert, Upload } from "lucide-react";
import type { Entry, Result } from "./lib";
import { Home, History, Levels, Sounds, Summary, Timeline, Unusual, type Settings } from "./pages";
import { Panel } from "./ui";

const NAV = [
  ["home", "Upload", Upload, false], ["summary", "Summary", LayoutDashboard, true], ["sounds", "Sounds", AudioLines, true],
  ["timeline", "Listen", Headphones, true], ["levels", "Loudness", Gauge, true], ["unusual", "Unusual", TriangleAlert, true],
  ["history", "History", HistoryIcon, false],
] as const;

function useRoute() {
  const read = () => location.hash.replace(/^#\/?/, "") || "home";
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const f = () => { setRoute(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  return route;
}
const go = (r: string) => { location.hash = `/${r}`; };

export default function App() {
  const route = useRoute();
  const [items, setItems] = useState<Entry[]>([]);
  const [cur, setCur] = useState<number>();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [name, setName] = useState<string>();
  const [seekReq, setSeekReq] = useState<number | null>(null);
  const [st, setSt] = useState<Settings>({ thr: 0.25, margin: 10, consec: 1, classifier: "panns" });
  const [fsdAvailable, setFsdAvailable] = useState(false);
  useEffect(() => {
    const request = new AbortController();
    fetch("/api/health", { signal: request.signal })
      .then((response) => response.ok ? response.json() : null)
      .then((status) => setFsdAvailable(status?.modules?.fsd50k === true))
      .catch(() => {});
    return () => request.abort();
  }, []);

  const nextId = useRef(1);
  const entry = items.find((i) => i.id === cur);

  async function run(f: File) {
    setBusy(true); setErr(""); setName(f.name);
    const form = new FormData();
    form.append("file", f); form.append("threshold", String(st.thr));
    form.append("classifier", st.classifier);
    form.append("margin_db", String(st.margin)); form.append("consecutive", String(st.consec));
    try {
      const rsp = await fetch("/api/analyze", { method: "POST", body: form });
      if (!rsp.ok) throw new Error((await rsp.json().catch(() => ({}))).detail ?? `Server error ${rsp.status}`);
      const result: Result = await rsp.json();
      const e: Entry = { id: nextId.current++, name: f.name, when: new Date(), result, url: URL.createObjectURL(f) };
      setItems((p) => [...p, e]); setCur(e.id); go("summary");
    } catch (x) {
      setErr(x instanceof Error ? x.message : "Could not reach the AcousticGuard server. Is it running on port 8000?");
    } finally { setBusy(false); }
  }
  const listen = (t: number) => { setSeekReq(t); go("timeline"); };

  let page;
  if (route === "home") page = <Home busy={busy} err={err} name={name} onPick={run} st={st} setSt={setSt} count={items.length} go={go} fsdAvailable={fsdAvailable} />;
  else if (route === "history") page = <History items={items} current={cur} go={go} open={(id) => { setCur(id); go("summary"); }} />;
  else if (!entry) page = (
    <Panel className="grid place-items-center gap-4 py-16 text-center">
      <p className="text-lg font-medium">Nothing to show yet</p>
      <p className="max-w-sm text-sm text-mute">Upload a recording first, then its results will appear on this page.</p>
      <button onClick={() => go("home")} className="flex h-10 items-center gap-2 rounded-full bg-cyan px-4 text-sm font-medium text-bg"><Upload className="h-4 w-4" />Upload a recording</button>
    </Panel>
  );
  else if (route === "summary") page = <Summary e={entry} go={go} />;
  else if (route === "sounds") page = <Sounds e={entry} listen={listen} />;
  else if (route === "timeline") page = <Timeline e={entry} seekReq={seekReq} clearSeek={() => setSeekReq(null)} />;
  else if (route === "levels") page = <Levels e={entry} listen={listen} />;
  else if (route === "unusual") page = <Unusual e={entry} listen={listen} />;
  else page = <Home busy={busy} err={err} name={name} onPick={run} st={st} setSt={setSt} count={items.length} go={go} fsdAvailable={fsdAvailable} />;

  const NavButtons = (cls: string) => NAV.map(([id, label, Icon, needs]) => {
    const on = route === id, off = needs && !entry;
    return (
      <button key={id} onClick={() => go(id)} disabled={off} aria-current={on ? "page" : undefined}
              className={`${cls} ${on ? "bg-cyan/12 text-cyan" : "text-mute hover:bg-cyan/8 hover:text-ink"} disabled:opacity-30`}>
        <Icon className="h-[18px] w-[18px] flex-none" strokeWidth={1.7} />{label}
      </button>
    );
  });

  return (
    <div className="mx-auto flex min-h-screen max-w-[88rem] gap-4 p-3 sm:p-4">
      <aside className="panel sticky top-4 hidden h-[calc(100vh-2rem)] w-[210px] flex-none flex-col p-4 md:flex" aria-label="Pages">
        <div className="mb-6 flex items-center gap-2.5 px-2 pt-1"><Radar className="h-7 w-7 text-cyan" strokeWidth={1.7} /><span className="text-lg font-semibold tracking-tight">AcousticGuard</span></div>
        <nav className="grid gap-1">{NavButtons("flex h-11 items-center gap-3 rounded-xl px-3 text-sm transition")}</nav>
        {entry && <p className="mt-auto truncate rounded-xl bg-panel2 px-3 py-2 text-xs text-mute">Viewing: {entry.name}</p>}
      </aside>

      <main className="min-w-0 flex-1">
        <header className="mb-4 flex items-center gap-3">
          <div className="flex items-center gap-2 md:hidden"><Radar className="h-6 w-6 text-cyan" /><span className="font-semibold">AcousticGuard</span></div>
          {route !== "home" && (
            <button onClick={() => go("home")} className="ml-auto flex h-10 items-center gap-2 rounded-full bg-cyan px-4 text-sm font-medium text-bg hover:brightness-110">
              <Plus className="h-4 w-4" />New analysis
            </button>
          )}
        </header>
        <nav className="mb-4 flex gap-1 overflow-x-auto md:hidden">{NavButtons("flex h-10 flex-none items-center gap-2 rounded-full px-3 text-sm")}</nav>
        <AnimatePresence mode="wait">
          <motion.div key={route} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
            {page}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}
