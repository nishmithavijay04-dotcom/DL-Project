# AcousticGuard: PANNs classifier + new dashboard (setup)

Do each step in order. Run commands from your AcousticGuard project folder unless told otherwise.

## 1. Fix the project folder first
The "whole project" zip is older than the results zip. Copy the `src/` folder and `config.yaml` from the
results zip over the ones in the project zip (this adds `src/anomaly/scoring.py`, which the code imports).

## 2. Copy in the new files
- `server.py` goes in the project root (next to `config.yaml`)
- `src/integration/panns_events.py` goes in `src/integration/`
- `frontend/` goes in the project root

## 3. Python side
    pip install -r requirements.txt
    pip install -r requirements_ui.txt
    uvicorn server:app --port 8000

The first start downloads the PANNs weights (a few hundred MB), so you need internet once.
Wait for "Application startup complete".
If it fails on Windows with a wget error, download the Cnn14 checkpoint from the PANNs Zenodo record
(zenodo.org/record/3987831) and class_labels_indices.csv from the AudioSet ontology page into a folder
called panns_data in your user folder, then start again.

## 4. Frontend (second terminal; needs Node.js 20.19 or newer)
    cd frontend
    npm install
    npm run dev

Open http://localhost:5173 and drop in an audio file.

## What changed
- The 10-class UrbanSound8K CNN is switched off in server.py. PANNs (527 AudioSet classes) replaces it.
- The class heatmap is gone. The page lists what was heard, when, and the model's confidence.
- Anomaly detection and noise levels work as before. Levels stay relative (dBFS(A)), not calibrated dB(A).
- The old Streamlit app still runs as a fallback, but its classifier tab stays disabled without the old checkpoint.
