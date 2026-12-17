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

## Optional trained FSD50K classifier

Import `notebooks/AcousticGuard_FSD50K_PANNs.ipynb` into a private Kaggle notebook.
Enable a GPU and internet access, then run the smoke check. After it passes, change
`FSD50K_MODE` to `full` in the setup cell and use **Save Version → Save & Run All**
with a GPU. The full run downloads about 7 GB of 16 kHz FLAC audio into temporary storage.
Its saved outputs include `fsd50k_full/panns_fsd50k_head.pt`, `metrics.json`,
and cached embeddings.

Review the held-out metrics before using the model. Copy the full-run checkpoint to
`models/classifier/fsd50k/panns_fsd50k_head.pt` and restart FastAPI. The dashboard then
offers **Trained broad sound tags (FSD50K)**. The smoke checkpoint is for pipeline
verification. Only a full-run checkpoint loads in the app.

FSD50K is described at https://zenodo.org/records/4060432. Its annotations are at
clip level. Training aggregates four-second window scores at clip level, so the
dashboard timeline still needs a separate check on annotated overlapping recordings.
