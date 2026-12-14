export interface Sound { label: string; confidence: number; windows: number; ranges: [number, number][]; danger: boolean }
export interface Alert { kind: "danger" | "anomaly" | "loud"; start: number; end: number; text: string }
export interface Result {
  file: string; duration: number; sounds: Sound[]; alerts: Alert[];
  noise: { unit: string; LAeq: number; LAFmax: number; L10: number; L50: number; L90: number; character: string;
           spread: number; episodes: number; times: number[]; levels: number[]; above: boolean[] };
  anomaly: { threshold: number; windows: { t: number; score: number; flag: boolean }[] } | null;
  spectrogram: number[][]; envelope: number[]; notes: string[];
}
export interface Entry { id: number; name: string; when: Date; result: Result; url: string }

export const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
export const secs = (s: number) => (s >= 90 ? `${(s / 60).toFixed(1)} minutes` : `${Math.round(s)} seconds`);
export const confWord = (c: number) => (c >= 0.7 ? "very likely" : c >= 0.5 ? "likely" : "possible");
export const totalSeconds = (s: Sound) => s.ranges.reduce((a, [x, y]) => a + (y - x), 0);

// Plain-language notes for common sounds (first keyword that matches wins).
const FRIENDLY: [string, string][] = [
  ["gunshot", "A sharp, very loud bang. It can also be a firework, a door slam or a balloon, so a person should check it."],
  ["explosion", "A sudden, very loud blast. Always worth a human check."],
  ["car alarm", "A repeating electronic alarm from a parked vehicle."],
  ["alarm", "A repeating warning tone, such as a smoke or building alarm."],
  ["siren", "A rising and falling warning tone, usually from an ambulance, police car or fire engine."],
  ["horn", "A vehicle horn, normally a short warning or a sign of heavy traffic."],
  ["jackhammer", "Loud repetitive hammering from road or building work."],
  ["drill", "A whirring power tool, usually from building or repair work."],
  ["hammer", "Repeated knocking or hammering."],
  ["speech", "People talking."],
  ["crowd", "Many voices at once."],
  ["children", "Kids playing or shouting."],
  ["scream", "A loud shout or cry. A person should check whether someone needs help."],
  ["music", "Music playing somewhere nearby."],
  ["dog", "A dog, often barking."],
  ["bark", "A dog barking."],
  ["cat", "A cat, often meowing."],
  ["bird", "Birds singing or calling."],
  ["wind", "Wind blowing across the microphone."],
  ["rain", "Rainfall."],
  ["thunder", "A rumble of thunder."],
  ["truck", "A heavy vehicle such as a lorry."],
  ["bus", "A bus passing or idling."],
  ["motorcycle", "A motorbike or scooter engine."],
  ["train", "A train or tram passing."],
  ["aircraft", "An aeroplane or helicopter overhead."],
  ["helicopter", "A helicopter overhead."],
  ["engine", "A running engine, often idling or revving."],
  ["vehicle", "Traffic on a road."],
  ["car", "Cars driving past."],
  ["footsteps", "People walking."],
  ["door", "A door opening, closing or slamming."],
  ["bell", "A bell ringing."],
  ["glass", "Glass clinking or breaking."],
  ["water", "Running or splashing water."],
];
export const friendly = (label: string) => {
  const l = label.toLowerCase();
  return FRIENDLY.find(([k]) => l.includes(k))?.[1] ?? null;
};

export const anomalyAlerts = (r: Result) => r.alerts.filter((a) => a.kind === "anomaly");
export const dangerSounds = (r: Result) => r.sounds.filter((s) => s.danger);

export function verdict(r: Result) {
  const d = dangerSounds(r), n = anomalyAlerts(r).length;
  const check = d.length > 0 || n > 0;
  const top = r.sounds.slice(0, 3).map((s) => s.label.toLowerCase());
  const list = top.length > 1 ? `${top.slice(0, -1).join(", ")} and ${top[top.length - 1]}` : top[0];
  const parts = [top.length ? `This recording is mostly ${list}.` : "No clear sounds were recognised in this recording."];
  if (d.length) parts.push(`${d.map((s) => s.label).join(" and ")} may have been heard, so a person should listen to it.`);
  if (n) parts.push(`${n} moment${n > 1 ? "s" : ""} sounded different from the everyday sounds the system knows.`);
  if (!check) parts.push("Nothing stood out as unusual.");
  return { check, title: check ? "Worth a closer listen" : "Looks normal", text: parts.join(" ") };
}

export function steadiness(spread: number) {
  if (spread < 5) return "very steady, with little difference between loud and quiet moments";
  if (spread < 12) return "moderately varied, with some louder moments standing out";
  return "very uneven, with big jumps between quiet and loud moments";
}

export function loudest(r: Result) {
  const { times, levels } = r.noise;
  const i = levels.indexOf(Math.max(...levels));
  return { t: times[i] ?? 0 };
}

export function timeline(r: Result) {
  const ev: { start: number; end: number; title: string; text: string; tone: "danger" | "anomaly" | "loud" | "sound" }[] = [];
  r.sounds.forEach((s) => s.ranges.forEach(([a, b]) =>
    ev.push({ start: a, end: b, title: s.label, text: `${confWord(s.confidence)} heard here`, tone: s.danger ? "danger" : "sound" })));
  r.alerts.filter((a) => a.kind !== "danger").forEach((a) =>
    ev.push({ start: a.start, end: a.end, title: a.kind === "loud" ? "Sudden loud moment" : "Unusual sound", text: a.text, tone: a.kind }));
  return ev.sort((x, y) => x.start - y.start);
}
