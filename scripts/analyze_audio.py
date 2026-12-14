"""Analyse one audio file from the command line (same engine as the dashboard).

  python scripts/analyze_audio.py data/demo/demo_street.wav
  python scripts/analyze_audio.py my_clip.mp3 --out reports/analysis --margin 12
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.integration.inference import AcousticGuardPipeline, save_result  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--out", default=str(ROOT / "reports" / "analysis"))
    ap.add_argument("--margin", type=float, default=None, help="loudness-alert margin above background (dB)")
    ap.add_argument("--confidence", type=float, default=None)
    ap.add_argument("--consecutive", type=int, default=None)
    args = ap.parse_args()

    pipe = AcousticGuardPipeline()
    res = pipe.analyze(args.audio, Path(args.audio).name, loud_margin_db=args.margin,
                       confidence_threshold=args.confidence, consecutive_windows=args.consecutive)
    s, nz = res["summary"], res["noise"]
    print(f"\nFile: {s['source']}   duration: {s['duration_s']:.1f} s   windows: {s['n_windows']}")
    print("Modules:", s["modules"])
    n = nz["summary"]
    print(f"\nNoise ({n['unit']}):  LAeq {n['LAeq']:.1f} | LAFmax {n['LAFmax']:.1f} | "
          f"L10 {n['L10']:.1f} | L50 {n['L50']:.1f} | L90 {n['L90']:.1f}")
    r = nz["report"]
    print(f"Character: {r['character']}; loud episodes: {r['n_loud_episodes']} "
          f"({100 * r['fraction_of_time_above_background_margin']:.0f}% of time > background+{r['margin_db']:.0f} dB)")
    print("\nAlerts per window:", s["alert_counts"])
    cols = [c for c in ["start_s", "end_s", "level", "known_labels", "anomaly_score", "primary_alert"] if c in res["windows"]]
    print(res["windows"][cols].round(3).to_string(index=False))
    for note in s["notes"]:
        print("NOTE:", note)
    j, c = save_result(res, args.out, Path(args.audio).stem)
    print(f"\nSaved: {j}\n       {c}")


if __name__ == "__main__":
    main()
