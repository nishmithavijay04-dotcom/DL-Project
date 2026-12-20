# AcousticGuard

AcousticGuard analyzes uploaded recordings for overlapping environmental sounds, unfamiliar acoustic patterns, and changes in relative loudness. The final app uses a **React dashboard and a FastAPI backend**. For the trained broad sound classifier, select **Trained broad sound tags (FSD50K)** in the dashboard.

## Run the final app

Use Python 3.12 with Node.js 20.19 or later in the 20.x series, or Node.js 22.12 or later. Run the following commands from the repository root to install the Python dependencies and start the API.

```text
python -m pip install -r requirements.txt -r requirements_ui.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

On first startup, the API downloads the shared PANNs CNN14 weights and label list into `panns_data` in your home directory. The [FSD50K head](models/classifier/fsd50k/panns_fsd50k_head.pt), [SONYC head](models/classifier/sonyc/panns_sonyc_head.pt), and [autoencoder](models/anomaly_detector/autoencoder.pt) are already included in this repository. Running an analysis requires no retraining.

Run the following commands in a second terminal from the repository root.

```text
cd frontend
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Select **Trained broad sound tags (FSD50K)** and upload an audio file. Use **Sounds** to review tags and **Unusual** to review alerts. Click **Listen** on an alert to jump to the relevant section of the recording.

If the FSD50K option is unavailable, check that the API has finished starting and that [the health endpoint](http://127.0.0.1:8000/api/health) shows `"fsd50k": true` under `modules`.

## How the final app works

1. **Prepare the recording.** FastAPI decodes the upload into mono audio at 22,050 Hz and analyzes overlapping four-second windows with a two-second hop.
2. **Classify sounds.** The classifier normalizes and resamples each window to 32 kHz for the pretrained CNN14 backbone. CNN14 produces a 2,048-dimensional embedding. The trained FSD50K head maps it through a 256-unit hidden layer to 200 scores. Sigmoid lets several labels apply to the same window. The dashboard opens with stock PANNs selected. FSD50K and the eight-category SONYC urban head are selectable alternatives.
3. **Check unfamiliar patterns.** The convolutional autoencoder reconstructs log-Mel features from peak-normalized audio. Reconstruction error above its saved validation threshold flags a window for review.
4. **Measure relative levels.** A-weighted noise analysis uses the original amplitude and reports metrics such as LAeq, LAFmax, L10, L50, and L90 in dBFS(A). These values describe the digital recording. Absolute sound pressure measurements require calibration.
5. **Return results for playback.** The API sends labels, alert ranges, noise measurements, a waveform envelope, and a spectrogram. The FSD50K path also rechecks short clips around prominent peaks using the same trained gunfire threshold. React displays an estimated audio peak when available and uses it to cue playback.

## Training and evaluation

The [FSD50K full-run notebook](notebooks/AcousticGuard_FSD50K_Full_Run.ipynb) trains the classification head on cached embeddings while keeping CNN14 frozen. It pools the highest window score per class to learn from clip-level annotations. The official split contains 36,796 training, 4,170 validation, and 10,231 test clips. Class thresholds are selected on validation data.

| Held-out FSD50K comparison on shared labels | mAP | Macro-F1 |
| --- | ---: | ---: |
| Stock PANNs | 0.4658 | 0.4488 |
| Trained FSD50K head | 0.5601 | 0.5202 |

The trained head reached **0.5613 mAP** across the full FSD50K vocabulary. In a small mixed-audio test, the focused recheck recovered **3 of 6** mixed gunshot effects, compared with **0 of 6** using regular windows. Neither pass raised a gunfire alert on the seven controls. Three quieter mixes still missed. Alerts are prompts for human review, and field performance needs further evaluation. See the [mixed-audio report](reports/evaluation/fsd50k_mixed_audio.md) and the [SONYC training notebook](notebooks/AcousticGuard_SONYC_PANNs.ipynb).

## Original Streamlit prototype

The original prototype uses a custom 10-class UrbanSound8K CNN with softmax, the autoencoder, and relative noise measurements. Its older heatmaps, CSV exports, and UrbanSound8K experiments are retained for comparison. Run this version from the repository root with `streamlit run app/streamlit_app.py`.

The original training and evaluation entry points are `scripts/prepare_urbansound8k.py`, `src.classification.train_urbansound8k`, `src.anomaly.train`, and `src.evaluation.robustness`. The [evaluation directory](reports/evaluation) contains the per-fold reports.

## Project layout

| Path | Purpose |
| --- | --- |
| [server.py](server.py) | FastAPI upload, model loading, and analysis results |
| [frontend/](frontend) | React dashboard and alert playback |
| [src/integration/](src/integration) | Classifier inference, transient review, and pipeline |
| [src/anomaly/](src/anomaly) and [src/noise_monitoring/](src/noise_monitoring) | Reconstruction-based anomaly scoring and relative noise measurements |
| [models/](models) and [notebooks/](notebooks) | Saved checkpoints and training notebooks |
| [reports/evaluation/](reports/evaluation) | Model and mixed-audio evaluation |
| [app/streamlit_app.py](app/streamlit_app.py) | Original Streamlit prototype |
