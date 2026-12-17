import { useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowRight, CheckCircle2, FileAudio, Headphones, History as HistoryIcon, Play, TriangleAlert, Upload } from "lucide-react";
import { Explain, Fact, Line, PageHead, Panel, RadarRing, Spectrum, CountUp } from "./ui";
import {
  confWord, dangerAlerts, friendly, loudest, mmss, mmssTenth, reviewStart, secs, steadiness, timeline, totalSeconds, verdict,
  CLASSIFIER_LABELS, type Classifier, type Entry,
} from "./lib";

type Go = (route: string) => void;
type Listen = (t: number) => void;
const TONE = { danger: "var(--color-rose)", anomaly: "var(--color-amber)", loud: "var(--color-cyan)", sound: "var(--color-deep)" } as const;

function Btn({ children, onClick, solid }: { children: ReactNode; onClick: () => void; solid?: boolean }) {
  return (
    <button onClick={onClick} className={`flex h-10 items-center gap-2 rounded-full px-4 text-sm transition ${
      solid ? "bg-cyan font-medium text-bg hover:brightness-110" : "border border-cyan/30 hover:bg-cyan/10"}`}>
      {children}
    </button>
  );
}
const ListenBtn = ({ t, listen }: { t: number; listen: Listen }) => (
  <button onClick={() => listen(t)} className="flex flex-none items-center gap-1.5 rounded-full border border-cyan/25 px-3 py-1 text-xs text-cyan hover:bg-cyan/10">
    <Play className="h-3 w-3" />Listen
  </button>
);

/* ------------------------------------------------------------------ Home / upload */
export interface Settings { thr: number; margin: number; consec: number; classifier: Classifier }
export function Home({ busy, err, name, onPick, st, setSt, count, go, fsdAvailable }: {
  busy: boolean; err: string; name?: string; onPick: (f: File) => void; st: Settings; setSt: (s: Settings) => void; count: number; go: Go; fsdAvailable: boolean;
}) {
  const [drag, setDrag] = useState(false);
  const slider = (label: string, val: string, help: string, k: "thr" | "margin" | "consec", min: number, max: number, step: number) => (
    <label className="block text-sm">
      <span className="flex justify-between"><span>{label}</span><b className="text-cyan">{val}</b></span>
      <input type="range" min={min} max={max} step={step} value={st[k]} onChange={(e) => setSt({ ...st, [k]: +e.target.value })} className="mt-2 w-full" />
      <span className="text-xs text-mute">{help}</span>
    </label>
  );
  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_300px]">
      <div className="grid gap-4">
        <label onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
               onDrop={(e) => { e.preventDefault(); setDrag(false); e.dataTransfer.files[0] && onPick(e.dataTransfer.files[0]); }}
               className={`panel flex cursor-pointer flex-col items-center gap-6 px-6 py-12 text-center transition ${drag ? "border-cyan/70 bg-cyan/5" : ""}`}>
          <input type="file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a" className="sr-only" onChange={(e) => e.target.files?.[0] && onPick(e.target.files[0])} />
          <RadarRing busy={busy} />
          {busy ? (
            <div><p className="text-xl font-medium">Listening to {name}</p>
              <p className="mt-1 text-sm text-mute">This takes a little while on a laptop. Please keep this page open.</p></div>
          ) : (
            <div>
              <p className="flex items-center justify-center gap-2 text-xl font-medium"><Upload className="h-5 w-5 text-cyan" />Drop a recording here</p>
              <p className="mt-1 text-sm text-mute">or click to choose a WAV, MP3, FLAC, OGG or M4A file</p>
            </div>
          )}
          {err && <p className="max-w-md rounded-xl bg-rose/10 px-4 py-3 text-sm text-rose">{err}</p>}
        </label>
        <Panel>
          <p className="mb-3 font-medium">How it works</p>
          <ol className="grid gap-3 text-sm leading-relaxed text-mute sm:grid-cols-3">
            <li><b className="text-ink">1. You upload a recording.</b><br />Any street, park or home recording works.</li>
            <li><b className="text-ink">2. The system listens.</b><br />It checks short pieces for known sounds, how loud it gets, and anything out of the ordinary.</li>
            <li><b className="text-ink">3. You get a plain summary.</b><br />What was heard, when, and whether anything needs a person to listen.</li>
          </ol>
        </Panel>
      </div>
      <div className="grid h-fit gap-4">
        <Panel>
          <p className="mb-4 text-sm text-mute">Settings (optional)</p>
          <div className="grid gap-5">
            <label className="grid gap-2 text-sm">
              <span>Sound classifier</span>
              <select value={st.classifier} disabled={busy}
                      onChange={(e) => setSt({ ...st, classifier: e.target.value as Classifier })}
                      className="w-full rounded-lg border border-cyan/25 bg-panel2 px-3 py-2 text-ink">
                <option value="panns">{CLASSIFIER_LABELS.panns}</option>
                <option value="sonyc">{CLASSIFIER_LABELS.sonyc}</option>
                {fsdAvailable && <option value="fsd50k">{CLASSIFIER_LABELS.fsd50k}</option>}
              </select>
              {st.classifier === "sonyc" && <span className="text-xs text-mute">Eight urban sound categories with fixed class thresholds.</span>}
            </label>
            {st.classifier === "panns" && slider("Sound sensitivity", st.thr.toFixed(2), "Lower finds more sounds, including weaker guesses.", "thr", 0.1, 0.6, 0.05)}
            {slider("Loudness alert", `${st.margin} dB`, "How far above the background counts as suddenly loud.", "margin", 3, 25, 1)}
            {slider("Unusual-sound strictness", String(st.consec), "Higher means fewer false alarms.", "consec", 1, 4, 1)}
          </div>
        </Panel>
        {count > 0 && <Btn onClick={() => go("history")}><HistoryIcon className="h-4 w-4" />Past analyses ({count})</Btn>}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ Summary */
export function Summary({ e, go }: { e: Entry; go: Go }) {
  const r = e.result, v = verdict(r), top = r.sounds[0], flagged = r.alerts.length;
  return (
    <div className="grid gap-4">
      <Panel className="relative overflow-hidden">
        <div className="absolute -right-16 -top-16 h-56 w-56 rounded-full blur-3xl" style={{ background: v.check ? "rgba(255,180,84,.14)" : "rgba(34,229,255,.14)" }} />
        <div className="relative">
          <p className="flex items-center gap-2 text-sm text-mute"><FileAudio className="h-4 w-4" />{r.file}, {mmss(r.duration)} long</p>
          <p className="mt-1 text-xs text-mute">{CLASSIFIER_LABELS[r.classifier ?? "panns"]}</p>
          <p className={`mt-4 inline-flex items-center gap-2 rounded-full px-3 py-1 text-sm font-medium ${v.check ? "bg-amber/15 text-amber" : "bg-cyan/12 text-cyan"}`}>
            {v.check ? <TriangleAlert className="h-4 w-4" /> : <CheckCircle2 className="h-4 w-4" />}{v.title}
          </p>
          <p className="mt-4 max-w-3xl text-[22px] font-medium leading-snug tracking-tight">{v.text}</p>
        </div>
      </Panel>
      <div className="grid gap-4 md:grid-cols-3">
        <Fact label="Main sound" note={top ? (friendly(top.label) ?? `${confWord(top.confidence)} present for about ${secs(totalSeconds(top))}.`) : "Nothing was recognised at the current sensitivity."}>
          <span className="text-[26px]">{top?.label ?? "None"}</span>
        </Fact>
        <Fact label="Different sounds heard" note="Each one is listed with when it happened on the Sounds page."><CountUp value={r.sounds.length} /></Fact>
        <Fact label="Moments to check" note={flagged ? "Possible hazards, unusual sounds or sudden loud moments. See Unusual moments." : "No hazards, unusual sounds or sudden loud moments."}><CountUp value={flagged} /></Fact>
      </div>
      <Explain title="How to read this page">
        The system cuts the recording into short overlapping pieces and listens to each one. The headline above is a summary of everything it found. It is a helpful first look, not a final judgement, so anything marked for checking should be listened to by a person.
      </Explain>
      <div className="flex flex-wrap gap-3">
        <Btn solid onClick={() => go("sounds")}>See every sound<ArrowRight className="h-4 w-4" /></Btn>
        <Btn onClick={() => go("timeline")}><Headphones className="h-4 w-4" />Listen with timeline</Btn>
        <Btn onClick={() => go("levels")}>Loudness</Btn>
        <Btn onClick={() => go("unusual")}>Unusual moments</Btn>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ Sounds */
export function Sounds({ e, listen }: { e: Entry; listen: Listen }) {
  const r = e.result;
  return (
    <div className="grid gap-4">
      <PageHead title="Sounds heard" sub="Everything the system recognised in this recording, strongest match first." />
      <Explain title="About the percentages">
        Each percentage is how sure the system is. <b>Very likely</b> is 70% or more, <b>likely</b> is 50 to 70%, and <b>possible</b> is below that. A sound can be real but still score low if it was quiet or overlapped with other noise.
      </Explain>
      {r.sounds.length === 0 && <Panel><p className="text-mute">No sound reached the sensitivity setting. Go back, lower the sensitivity and upload the file again.</p></Panel>}
      <div className="grid gap-4 md:grid-cols-2">
        {r.sounds.map((s) => (
          <Panel key={s.label} className="flex flex-col gap-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-xl font-semibold tracking-tight">{s.label}</h3>
                <p className="text-sm text-mute">{confWord(s.confidence)} ({Math.round(s.confidence * 100)}%)</p>
              </div>
              {s.danger && <span className="rounded-full bg-rose/15 px-2.5 py-1 text-xs font-medium text-rose">needs a person to check</span>}
            </div>
            <p className="text-sm leading-relaxed text-ink/90">{friendly(s.label) ?? "The system recognised this sound but has no short description for it yet."}</p>
            <p className="text-sm text-mute">Heard for about {secs(totalSeconds(s))} in total. Times are rounded to the system&rsquo;s 4-second listening pieces.</p>
            <div className="mt-auto flex flex-wrap gap-2">
              {s.ranges.map(([a, b]) => (
                <button key={a} onClick={() => listen(a)} className="flex items-center gap-1.5 rounded-full border border-cyan/25 px-3 py-1 text-xs text-cyan hover:bg-cyan/10">
                  <Play className="h-3 w-3" />{mmss(a)} to {mmss(b)}
                </button>
              ))}
            </div>
          </Panel>
        ))}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ Timeline */
export function Timeline({ e, seekReq, clearSeek }: { e: Entry; seekReq: number | null; clearSeek: () => void }) {
  const r = e.result, audio = useRef<HTMLAudioElement>(null), [time, setTime] = useState(0), ev = timeline(r);
  const seek = (t: number, play = true) => { const a = audio.current; if (!a) return; a.currentTime = t; setTime(t); if (play) a.play().catch(() => {}); };
  useEffect(() => { if (seekReq !== null) { seek(seekReq); clearSeek(); } }, [seekReq]);   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const a = audio.current; if (!a) return;
    const f = () => setTime(a.currentTime); a.addEventListener("timeupdate", f);
    return () => a.removeEventListener("timeupdate", f);
  }, []);
  return (
    <div className="grid gap-4">
      <PageHead title="Listen and follow along" sub="Play the recording and see what was happening at each moment." />
      <Panel>
        <Spectrum r={r} time={time} onSeek={(t) => seek(t, false)} />
        <audio ref={audio} src={e.url} controls className="mt-3" />
      </Panel>
      <Explain title="How to read the colourful picture">
        Read time from left to right. Lower frequencies, such as engine hum, appear near the bottom. Higher frequencies, such as whistles, appear near the top. Brighter areas show more energy at that frequency. Click the spectrogram or waveform to jump to that moment.
      </Explain>
      <Panel>
        <p className="mb-3 font-medium">What happened, in order</p>
        {ev.length === 0 ? <p className="text-mute">Nothing was recognised.</p> : (
          <ol className="grid gap-2">
            {ev.map((x, i) => (
              <li key={i} className="flex items-center gap-3 rounded-xl bg-panel2 p-3">
                <span className="h-9 w-1 flex-none rounded-full" style={{ background: TONE[x.tone] }} />
                <span className="w-24 flex-none text-sm font-medium">{mmssTenth(x.start)} to {mmssTenth(x.end)}</span>
                <span className="min-w-0 flex-1 text-sm">
                  <b className="font-medium">{x.title}</b><br /><span className="text-mute">{x.text}</span>
                  {x.peak_s !== undefined && <span className="block text-mute">Estimated audio peak at {mmssTenth(x.peak_s)}</span>}
                </span>
                <ListenBtn t={reviewStart(x)} listen={(t) => seek(t)} />
              </li>
            ))}
          </ol>
        )}
      </Panel>
    </div>
  );
}

/* ------------------------------------------------------------------ Levels */
export function Levels({ e, listen }: { e: Entry; listen: Listen }) {
  const n = e.result.noise, peak = loudest(e.result);
  return (
    <div className="grid gap-4">
      <PageHead title="Loudness" sub="How loud the recording was, and how much it changed." />
      <Explain title="Read this first">
        These numbers are <b>relative to this one recording</b>. The microphone was not calibrated, so they are not real-world decibels. Use them to compare quiet and loud moments inside the same file, not to compare different files. Numbers closer to zero mean louder.
      </Explain>
      <div className="grid gap-4 md:grid-cols-3">
        <Fact label={`Typical level (${n.unit})`} note="The overall average loudness of the recording."><CountUp value={n.LAeq} decimals={1} /></Fact>
        <Fact label={`Background (${n.unit})`} note="How loud it is during the quietest stretches, so roughly the constant hum of the place."><CountUp value={n.L90} decimals={1} /></Fact>
        <Fact label={`Loud moments (${n.unit})`} note="How loud it gets during the louder stretches."><CountUp value={n.L10} decimals={1} /></Fact>
      </div>
      <Panel>
        <p className="mb-2 font-medium">Loudness over time</p>
        <Line xs={n.times} ys={n.levels} refs={[{ y: n.L10, label: "loud" }, { y: n.L50, label: "middle" }, { y: n.L90, label: "quiet" }]} flags={n.above} />
        <p className="mt-2 text-xs text-mute">Higher on the line means louder. Red dots mark moments well above the background.</p>
      </Panel>
      <Panel className="flex flex-wrap items-center justify-between gap-3">
        <p className="max-w-2xl text-sm leading-relaxed">
          This recording is <b>{steadiness(n.spread)}</b>. The loudest part is around <b>{mmss(peak.t)}</b>, and there {n.episodes === 1 ? "was" : "were"} <b>{n.episodes}</b> sudden loud episode{n.episodes === 1 ? "" : "s"}.
        </p>
        <ListenBtn t={peak.t} listen={listen} />
      </Panel>
    </div>
  );
}

/* ------------------------------------------------------------------ Unusual */
export function Unusual({ e, listen }: { e: Entry; listen: Listen }) {
  const r = e.result, an = r.anomaly, bad = dangerAlerts(r);
  const kinds = { danger: "Possible hazard sound", anomaly: "Unusual sound", loud: "Sudden loud moment" } as const;
  return (
    <div className="grid gap-4">
      <PageHead title="Unusual moments" sub="Anything the system thinks a person should listen to." />
      <Explain title="Unusual does not mean dangerous">
        The system has learned what everyday city sounds are like. A moment is marked <b>unusual</b> when it does not match those sounds, for example a strange machine noise or a rare event. It is a prompt to listen, not a warning of danger. <b>Hazard sounds</b> (sirens, bangs, alarms) are marked separately because they can matter even when they are common.
      </Explain>
      <Panel>
        <p className="mb-3 font-medium">{r.alerts.length ? `${r.alerts.length} moment${r.alerts.length > 1 ? "s" : ""} to check` : "Nothing to check"}</p>
        {r.alerts.length === 0 ? (
          <p className="flex items-center gap-2 text-sm text-mute"><CheckCircle2 className="h-4 w-4 text-cyan" />No hazard sounds, unusual sounds or sudden loud moments were found.</p>
        ) : (
          <ul className="grid gap-2">
            {r.alerts.map((a, i) => (
              <li key={i} className="flex items-center gap-3 rounded-xl bg-panel2 p-3">
                <span className="h-9 w-1 flex-none rounded-full" style={{ background: TONE[a.kind] }} />
                <span className="w-24 flex-none text-sm font-medium">{mmssTenth(a.start)} to {mmssTenth(a.end)}</span>
                <span className="min-w-0 flex-1 text-sm">
                  <b className="font-medium">{kinds[a.kind]}</b><br /><span className="text-mute">{a.text}</span>
                  {a.peak_s !== undefined && <span className="block text-mute">Estimated audio peak at {mmssTenth(a.peak_s)}</span>}
                </span>
                <ListenBtn t={reviewStart(a)} listen={listen} />
              </li>
            ))}
          </ul>
        )}
        {bad.length > 0 && <p className="mt-3 text-xs text-mute">Hazard sounds can be false alarms. A siren on a radio or a firework can sound like the real thing.</p>}
      </Panel>
      <Panel>
        <p className="mb-2 font-medium">How unusual each moment was</p>
        {an ? (
          <>
            <Line xs={an.windows.map((w) => w.t)} ys={an.windows.map((w) => w.score)} refs={[{ y: an.threshold, label: "limit" }]} flags={an.windows.map((w) => w.flag)} />
            <p className="mt-2 text-xs text-mute">The higher the line, the less the sound matched everyday sounds. A red dot means it crossed the limit. {!an.windows.some((w) => w.flag) && "Nothing crossed the limit here."}</p>
          </>
        ) : <p className="text-sm text-mute">The unusual-sound detector is not loaded, so this part was skipped.</p>}
      </Panel>
    </div>
  );
}

/* ------------------------------------------------------------------ History */
export function History({ items, current, open, go }: { items: Entry[]; current?: number; open: (id: number) => void; go: Go }) {
  return (
    <div className="grid gap-4">
      <PageHead title="Past analyses" sub="Recordings you analysed in this session. They are cleared if you refresh or close the page." />
      {items.length === 0 && <Panel><p className="text-mute">Nothing yet. Upload a recording to get started.</p></Panel>}
      {[...items].reverse().map((it) => {
        const v = verdict(it.result);
        return (
          <button key={it.id} onClick={() => open(it.id)} className={`panel flex flex-wrap items-center gap-4 p-5 text-left transition hover:border-cyan/40 ${it.id === current ? "border-cyan/50" : ""}`}>
            <FileAudio className="h-6 w-6 flex-none text-cyan" strokeWidth={1.6} />
            <span className="min-w-0 flex-1">
              <b className="block truncate font-medium">{it.name}</b>
              <span className="text-sm text-mute">{it.when.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}, {mmss(it.result.duration)} long. {it.result.sounds.slice(0, 3).map((s) => s.label).join(", ") || "No sounds recognised"}</span>
            </span>
            <span className={`rounded-full px-3 py-1 text-xs font-medium ${v.check ? "bg-amber/15 text-amber" : "bg-cyan/12 text-cyan"}`}>{v.title}</span>
          </button>
        );
      })}
      <div><Btn solid onClick={() => go("home")}><Upload className="h-4 w-4" />Analyse another recording</Btn></div>
    </div>
  );
}
