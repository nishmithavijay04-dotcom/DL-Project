import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { animate } from "motion/react";
import { AudioLines, Lightbulb } from "lucide-react";
import type { Result } from "./lib";
import { mmss } from "./lib";

export function Panel({ children, className = "", id }: { children: ReactNode; className?: string; id?: string }) {
  return <section id={id} className={`panel p-5 ${className}`}>{children}</section>;
}

export function PageHead({ title, sub }: { title: string; sub: string }) {
  return (
    <div className="mb-5">
      <h2 className="text-[26px] font-semibold tracking-tight">{title}</h2>
      <p className="mt-1 max-w-2xl text-sm leading-relaxed text-mute">{sub}</p>
    </div>
  );
}

/** "What this means" box: the plain-language explanation that sits beside each result. */
export function Explain({ title = "What this means", children }: { title?: string; children: ReactNode }) {
  return (
    <div className="flex gap-3 rounded-2xl border border-cyan/15 bg-cyan/[0.05] p-4">
      <Lightbulb className="mt-0.5 h-5 w-5 flex-none text-cyan" strokeWidth={1.7} />
      <div className="text-sm leading-relaxed text-ink/90">
        <p className="mb-1 font-medium text-cyan">{title}</p>
        {children}
      </div>
    </div>
  );
}

export function CountUp({ value, decimals = 0 }: { value: number; decimals?: number }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    const c = animate(0, value, { duration: 1.1, ease: [0.22, 1, 0.36, 1], onUpdate: setV });
    return () => c.stop();
  }, [value]);
  return <>{v.toFixed(decimals)}</>;
}

export function Fact({ label, children, note }: { label: string; children: ReactNode; note: string }) {
  return (
    <Panel className="flex min-h-[148px] flex-col justify-between">
      <p className="text-sm text-mute">{label}</p>
      <p className="my-2 text-[36px] font-semibold leading-none tracking-tight text-cyan">{children}</p>
      <p className="text-xs leading-relaxed text-mute">{note}</p>
    </Panel>
  );
}

export function RadarRing({ busy }: { busy: boolean }) {
  return (
    <div className="relative mx-auto aspect-square w-[min(280px,70vw)]">
      <svg viewBox="0 0 200 200" className="absolute inset-0" fill="none" stroke="rgba(34,229,255,.28)" strokeWidth=".6">
        {[96, 72, 48, 24].map((r) => <circle key={r} cx="100" cy="100" r={r} />)}
        <path d="M100 4V196M4 100H196M32 32L168 168M168 32L32 168" strokeOpacity=".35" />
        <circle cx="100" cy="100" r="96" stroke="rgba(34,229,255,.7)" strokeWidth="1.4" />
      </svg>
      <div className={`sweep absolute inset-[2%] rounded-full ${busy ? "fast" : ""}`}
           style={{ background: "conic-gradient(from 0deg, transparent 0 290deg, rgba(34,229,255,.5) 360deg)",
                    WebkitMask: "radial-gradient(circle, #000 98%, transparent 100%)" }} />
      <div className="absolute inset-0 grid place-items-center"><AudioLines className="h-9 w-9 text-cyan" strokeWidth={1.6} /></div>
    </div>
  );
}

export function Spectrum({ r, time, onSeek }: { r: Result; time: number; onSeek: (t: number) => void }) {
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = cv.current, S = r.spectrogram;
    if (!c || !S.length || !S[0].length) return;
    const height = S.length, width = S[0].length;
    c.width = width;
    c.height = height;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(width, height);
    const palette = [[4, 10, 21], [19, 46, 99], [0, 122, 153], [55, 214, 209], [255, 244, 171]];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const value = Math.min(1, Math.max(0, S[height - 1 - y][x]));
        const color = Math.pow(value, 0.75) * (palette.length - 1);
        const band = Math.min(Math.floor(color), palette.length - 2);
        const mix = color - band;
        const pixel = (y * width + x) * 4;
        for (let channel = 0; channel < 3; channel++) {
          img.data[pixel + channel] = palette[band][channel] * (1 - mix) + palette[band + 1][channel] * mix;
        }
        img.data[pixel + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [r]);
  const env = r.envelope, n = env.length;
  const wave = useMemo(() => env.map((v, i) => `${i === 0 ? "M" : "L"}${i} ${30 - v * 28}`).join("") +
                             [...env].reverse().map((v, i) => `L${n - 1 - i} ${30 + v * 28}`).join("") + "Z", [env, n]);
  const pos = r.duration > 0 ? Math.min(100, Math.max(0, time / r.duration * 100)) : 0;
  const ticks = r.duration >= 12 ? [0, 0.25, 0.5, 0.75, 1] : r.duration >= 2 ? [0, 0.5, 1] : [0, 1];
  const formatTime = (seconds: number) => r.duration < 10 ? `${seconds.toFixed(1)} s` : mmss(seconds);
  return (
    <figure className="m-0">
      <figcaption className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium">Spectrogram</span>
        <span className="flex items-center gap-2 text-xs text-mute">
          <span>Less energy</span>
          <span aria-hidden="true" className="h-2 w-16 rounded-full bg-[linear-gradient(90deg,#132e63,#007a99,#37d6d1,#fff4ab)]" />
          <span>More energy</span>
        </span>
      </figcaption>
      <div className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-2 sm:gap-x-3">
        <div className="flex h-[270px] flex-col justify-between py-1 text-xs text-mute sm:h-[320px] lg:h-[380px]" aria-label="Frequency">
          <span>High</span>
          <span>Low</span>
        </div>
        <div className="min-w-0">
          <div className="relative cursor-pointer overflow-hidden rounded-xl ring-1 ring-inset ring-cyan/20" role="presentation"
               onClick={(e) => { const b = e.currentTarget.getBoundingClientRect(); onSeek(((e.clientX - b.left) / b.width) * r.duration); }}>
            <canvas ref={cv} aria-label="Frequency energy over time" className="block h-[270px] w-full bg-bg sm:h-[320px] lg:h-[380px]" />
            <svg viewBox={`0 0 ${n} 60`} preserveAspectRatio="none" aria-hidden="true" className="block h-[60px] w-full bg-[#050c13]">
              <path d={wave} fill="var(--color-deep)" />
            </svg>
            <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-white/95 shadow-[0_0_4px_#000]" style={{ left: `clamp(0px, ${pos}%, calc(100% - 2px))` }} />
          </div>
          <div className="relative mt-2 h-4 text-xs tabular-nums text-mute" aria-label="Time">
            {ticks.map((tick) => (
              <span key={tick} className="absolute" style={{ left: `${tick * 100}%`, transform: `translateX(-${tick === 0 ? 0 : tick === 1 ? 100 : 50}%)` }}>
                {formatTime(tick * r.duration)}
              </span>
            ))}
          </div>
        </div>
      </div>
    </figure>
  );
}

export function Line({ xs, ys, refs = [], flags }: { xs: number[]; ys: number[]; refs?: { y: number; label: string }[]; flags?: boolean[] }) {
  const W = 600, H = 190, P = 14;
  const all = [...ys, ...refs.map((q) => q.y)];
  const lo = Math.min(...all), hi = Math.max(...all), t0 = xs[0] ?? 0, t1 = xs[xs.length - 1] ?? 1;
  const X = (t: number) => P + ((t - t0) / (t1 - t0 || 1)) * (W - 2 * P - 70);
  const Y = (v: number) => H - P - ((v - lo) / (hi - lo || 1)) * (H - 2 * P);
  const d = ys.map((v, i) => `${i ? "L" : "M"}${X(xs[i]).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
      <defs><linearGradient id="fill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#22e5ff" stopOpacity=".28" /><stop offset="1" stopColor="#22e5ff" stopOpacity="0" /></linearGradient></defs>
      <path d={`${d}L${X(xs[xs.length - 1])} ${H - P}L${X(xs[0])} ${H - P}Z`} fill="url(#fill)" />
      {refs.map((q) => (
        <g key={q.label}>
          <line x1={P} x2={W - 68} y1={Y(q.y)} y2={Y(q.y)} stroke="rgba(126,152,168,.55)" strokeDasharray="4 5" />
          <text x={W - 64} y={Y(q.y) + 4} fontSize="11" fill="#7e98a8">{q.label}</text>
        </g>
      ))}
      <path d={d} fill="none" stroke="#22e5ff" strokeWidth="2" strokeLinejoin="round" />
      {flags?.map((f, i) => f && <circle key={i} cx={X(xs[i])} cy={Y(ys[i])} r="4.5" fill="var(--color-rose)" />)}
    </svg>
  );
}
