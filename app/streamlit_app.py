"""AcousticGuard dashboard - upload an audio file, get sound events, anomalies and noise analysis.

  streamlit run app/streamlit_app.py
"""
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_config  # noqa: E402
from src.integration.inference import AcousticGuardPipeline  # noqa: E402
from src.preprocessing.audio_loader import load_audio  # noqa: E402

st.set_page_config(page_title="AcousticGuard", page_icon="🔊", layout="wide")


@st.cache_resource(show_spinner="Loading models ...")
def get_pipeline():
    return AcousticGuardPipeline(load_config())


pipe = get_pipeline()
cfg = pipe.cfg

# --------------------------------------------------------------------- sidebar
st.sidebar.title("🔊 AcousticGuard")
st.sidebar.caption("Urban sound classification, anomaly detection and noise analysis for uploaded audio.")
st.sidebar.subheader("Modules")
for name, ok in pipe.modules.items():
    st.sidebar.write(("✅ " if ok else "⚠️ ") + name)
st.sidebar.subheader("Settings")
conf = st.sidebar.slider("Classifier confidence threshold", 0.3, 0.95, float(cfg["decision"]["confidence_threshold"]), 0.05)
margin = st.sidebar.slider("Loudness alert: dB above background (L90)", 3.0, 25.0, float(cfg["noise"]["loud_margin_db"]), 1.0)
consec = st.sidebar.slider("Anomaly: consecutive windows needed", 1, 4, int(cfg["decision"]["consecutive_anomaly_windows"]))
offset_txt = st.sidebar.text_input("Calibration offset in dB (leave empty if unknown)", "",
                                   help="Only fill this if you measured a reference. Empty = relative levels only.")
try:
    offset = float(offset_txt) if offset_txt.strip() else None
except ValueError:
    st.sidebar.error("Offset must be a number"); offset = None

st.title("AcousticGuard - uploaded audio analysis")
for w in pipe.load_warnings:
    st.warning(w)

up = st.file_uploader("Upload an audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])
demo = ROOT / "data" / "demo" / "demo_street.wav"
use_demo = demo.exists() and st.button("…or analyse the synthetic demo file")

if up is None and not use_demo and "result" not in st.session_state:
    st.info("Upload a recording (any length; 10-120 s works well) to start.")
    st.stop()

if up is not None or use_demo:
    if up is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
            tmp.write(up.getbuffer()); path, name = tmp.name, up.name
    else:
        path, name = str(demo), demo.name
    with st.spinner("Analysing ..."):
        y = load_audio(path, pipe.sr)
        res = pipe.analyze(y, name, confidence_threshold=conf, loud_margin_db=margin,
                           calibration_offset_db=offset, consecutive_windows=consec)
        st.session_state["result"], st.session_state["y"] = res, y
res, y = st.session_state["result"], st.session_state["y"]
s, nz, df = res["summary"], res["noise"], res["windows"]
sr = pipe.sr

# --------------------------------------------------------------------- overview
c1, c2, c3, c4 = st.columns(4)
c1.metric("Duration", f"{s['duration_s']:.1f} s")
c2.metric("Windows analysed", s["n_windows"])
c3.metric("Windows with alerts", s["n_alert_windows"])
c4.metric(f"LAeq ({'est. dB(A)' if offset is not None else 'relative dBFS(A)'})", f"{nz['summary']['LAeq']:.1f}")
for note in s["notes"]:
    st.caption("ℹ️ " + note)
buf = io.BytesIO(); sf.write(buf, y, sr, format="WAV"); st.audio(buf.getvalue(), format="audio/wav")

tab_ev, tab_an, tab_noise, tab_src, tab_data = st.tabs(
    ["Sound events", "Anomalies", "Noise levels", "Sources vs loudness", "Windows & export"])

with tab_ev:
    if not pipe.modules["classifier"]:
        st.warning("Classifier not trained yet - run Phase 3 (see README).")
    else:
        classes = s["classes"]
        z = df[[f"p_{c}" for c in classes]].values.T
        fig = go.Figure(go.Heatmap(z=z, x=df["start_s"] + 2.0, y=classes, zmin=0, zmax=1, colorscale="Viridis",
                                   colorbar=dict(title="prob.")))
        fig.update_layout(height=380, xaxis_title="time (s, window centre)", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df[["start_s", "end_s", "top_label", "top_prob", "known_labels"]].round(2), width="stretch")

with tab_an:
    if not pipe.modules["anomaly"]:
        st.warning("Anomaly detector not trained yet - run Phase 5 (see README).")
    else:
        st.caption("Anomaly = **different from the normal sounds the autoencoder was trained on**. "
                   "It is not a danger score.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["start_s"] + 2.0, y=df["anomaly_score"], mode="lines+markers", name="reconstruction error"))
        fig.add_hline(y=pipe.detector.threshold, line_dash="dash", line_color="red", annotation_text="threshold")
        fig.update_layout(height=320, xaxis_title="time (s)", yaxis_title="error (MSE)", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        flagged = df[df["anomaly_confirmed"]]
        st.write(f"**{len(flagged)}** confirmed anomalous window(s).")
        for _, r in flagged.iterrows():
            a, b = int(r.start_s * sr), int(r.end_s * sr)
            seg = io.BytesIO(); sf.write(seg, y[a:b], sr, format="WAV")
            st.write(f"{r.start_s:.1f}-{r.end_s:.1f} s · peak near {r.anomaly_peak_s:.1f} s · "
                     f"heard as: {r.known_labels or 'nothing confident'}")
            st.audio(seg.getvalue(), format="audio/wav")
    spec = pipe.full_spectrogram(y)
    fig = go.Figure(go.Heatmap(z=spec, x=np.arange(spec.shape[1]) * cfg["audio"]["hop_length"] / sr, colorscale="Magma",
                               colorbar=dict(title="scaled dB")))
    fig.update_layout(height=320, xaxis_title="time (s)", yaxis_title="Mel bin", margin=dict(l=0, r=0, t=10, b=0),
                      title="Log-Mel spectrogram (what the CNNs see)")
    st.plotly_chart(fig, width="stretch")

with tab_noise:
    n, r = nz["summary"], nz["report"]
    unit = n["unit"]
    cols = st.columns(5)
    for col, key in zip(cols, ["LAeq", "LAFmax", "L10", "L50", "L90"]):
        col.metric(key, f"{n[key]:.1f}")
    st.caption(f"Unit: {unit}. L90 ≈ background level, L10 ≈ level of the louder moments.")
    t, lev = nz["interval_times_s"], nz["interval_levels"] + (offset or 0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=lev, mode="lines", name="level per interval"))
    above = nz["interval_above_margin"]
    fig.add_trace(go.Scatter(x=t[above], y=lev[above], mode="markers", name="above background + margin",
                             marker=dict(color="red", size=8)))
    for key, dash in (("L10", "dot"), ("L50", "dash"), ("L90", "dot")):
        fig.add_hline(y=n[key], line_dash=dash, line_color="gray", annotation_text=key)
    fig.update_layout(height=340, xaxis_title="time (s)", yaxis_title=unit, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.write(f"**Character:** {r['character']}. Loud moments rise **{r['dynamic_spread_L10_minus_L90']:.1f} dB** above "
             f"the background (L10 - L90). {r['n_loud_episodes']} loud episode(s), "
             f"{100 * r['fraction_of_time_above_background_margin']:.0f}% of the time more than "
             f"{r['margin_db']:.0f} dB above background.")
    if nz["cpcb"]:
        st.subheader("CPCB limit check (estimate - needs a valid calibration offset)")
        st.table([{k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()} for row in nz["cpcb"]])
    else:
        st.info("No calibration offset set, so this app cannot say whether a legal noise limit is exceeded - "
                "only how the recording varies relative to its own background.")

with tab_src:
    if s["source_activity_fraction_of_windows"]:
        act = s["source_activity_fraction_of_windows"]
        items = sorted(act.items(), key=lambda kv: -kv[1])
        fig = go.Figure(go.Bar(x=[k for k, _ in items], y=[100 * v for _, v in items]))
        fig.update_layout(height=300, yaxis_title="% of windows where detected",
                          margin=dict(l=0, r=0, t=10, b=0), title="Source activity (by time, not by energy)")
        st.plotly_chart(fig, width="stretch")
        lv = s["level_vs_average_by_source_db"]
        if lv:
            items = sorted(lv.items(), key=lambda kv: -kv[1])
            fig = go.Figure(go.Bar(x=[k for k, _ in items], y=[v for _, v in items],
                                   marker_color=["crimson" if v > 0 else "steelblue" for _, v in items]))
            fig.update_layout(height=300, yaxis_title="dB vs recording average",
                              margin=dict(l=0, r=0, t=10, b=0), title="Windows containing each source: louder or quieter than average?")
            st.plotly_chart(fig, width="stretch")
        st.caption("With only one recording this shows association, not proof that a source CAUSED the loudness.")
    else:
        st.warning("Needs the trained classifier.")

with tab_data:
    st.dataframe(df.round(3), width="stretch")
    st.download_button("Download windows (CSV)", df.to_csv(index=False), file_name="acousticguard_windows.csv")
    from src.common import _json_default
    import json
    payload = {"summary": s, "noise": nz, "windows": df.replace({np.nan: None}).to_dict(orient="records")}
    st.download_button("Download full report (JSON)", json.dumps(payload, default=_json_default, indent=2),
                       file_name="acousticguard_report.json")
