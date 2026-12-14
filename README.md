# AcousticGuard

CNN-based **urban sound classification**, **anomaly detection** and **noise analysis** for
**uploaded audio files** (deep learning course project). PyTorch, CNN-only models, Streamlit dashboard.

*Scope of this version:* uploaded audio only - no live microphone, and no calibration hardware
(so noise levels are **relative**, see "What the noise module can and cannot say").

```
audio file ─> raw mono 22 050 Hz ─┬─> A-weighting ─> levels, L10/L50/L90, LAFmax       Module C
                                  └─> 4 s windows (2 s hop) ─> log-Mel 1x128x345
                                           ├─> CNN classifier        Module A
                                           └─> autoencoder error     Module B
                          all ─> decision engine ─> alerts, report, dashboard
```

## 0. Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # GPU users: install the CUDA build of torch first
python tests/test_smoke.py                               # 8 quick checks, should all print "ok"
```

## 1. Try the whole pipeline in 5 minutes (no downloads, synthetic sounds)
```bash
python scripts/make_demo_data.py                         # fake UrbanSound8K-shaped data + demo audio
python scripts/prepare_urbansound8k.py --root data/raw/UrbanSound8K_demo
python -m src.classification.train_urbansound8k --epochs 3
python -m src.anomaly.train --epochs 3
python scripts/analyze_audio.py data/demo/demo_street.wav
streamlit run app/streamlit_app.py
```
Synthetic results only prove the code runs - the numbers mean nothing.

## 2. Real run (run order)
| Phase | Command | Output |
|---|---|---|
| 1 data | `python scripts/download_urbansound8k.py` (6 GB) | `data/raw/UrbanSound8K/` |
| 2 prep | `python scripts/prepare_urbansound8k.py` | cached 4 s waveforms + `manifest.csv` |
| 3 classifier | `python -m src.classification.train_urbansound8k` (add `--cv` for all 10 folds) | `models/classifier/urbansound8k/fold10/best.pt`, metrics, confusion matrix |
| 4 SONYC (optional) | download SONYC-UST v2.3 to `data/raw/SONYC_UST/`, then `python scripts/prepare_sonyc.py` and `python -m src.classification.train_sonyc` | multi-label model |
| 5 anomaly | `python -m src.anomaly.train` (ablation: `--noise-aug --tag _noiseaug`) | `models/anomaly_detector/autoencoder.pt` + threshold json |
| 6 experiments | `python -m src.evaluation.robustness --task classifier` and `--task anomaly` | `experiments/results/*.csv/png` |
| 7 dashboard | `streamlit run app/streamlit_app.py` | upload a file, explore results |

Everything is configured in `config.yaml` (window size, hyper-parameters, normal/abnormal class lists, thresholds, zones).

## 3. Design decisions (and what changed from the first blueprint)
1. **Autoencoder bottleneck.** The original design had almost no compression (43 008 latent values for a 44 160-value input), so it could copy anything. Now: 8 x 8 x 22 = 1 408 values (~31x smaller). Upsampling uses exact x2 `ConvTranspose2d`, and inputs of any length are padded/cropped, so 345 frames work.
2. **UrbanSound8K is single-label** -> softmax + cross-entropy. **SONYC-UST is multi-label** -> sigmoid + BCE, with per-class thresholds tuned on the validation split.
3. **SONYC labels are clip-level (10 s)**, so the SONYC model trains on whole clips. There are no event timestamps in SONYC; the dashboard timeline comes from sliding-window inference.
4. **"Anomaly" = different from the normal training classes**, not "dangerous". Which classes are normal/abnormal is explicit in `config.yaml`; results are reported per held-out class.
5. **Threshold:** 99.9th percentile of validation errors (99th would give ~18 false alarms/hour at a 2 s hop). `est_false_alarms_per_hour` is reported, and `consecutive_anomaly_windows` can cut it further.
6. **Raw vs normalised audio.** Models see peak-normalised audio; the noise module always uses the raw, un-normalised signal.
7. **Loudness alerts** also use a Fast-weighted *peak* test, because a 4 s average hides short impulses (a gunshot barely moves LAeq).
8. Batch norm sits **before** ReLU in the CNN (standard order), a small deviation from the blueprint table.

## 4. What the noise module can and cannot say
Without a calibrated microphone the app reports levels in **dBFS(A)** (relative to digital full scale).
* **Can:** background level (L90), typical level (L50), louder moments (L10), how far events rise above the background, how much of the time and in how many episodes the recording is well above background, which detected sources coincide with louder windows. Compare two recordings only if they came from the same device and gain.
* **Cannot:** say that a place "exceeds 55 dB(A)" or any CPCB limit. The CPCB comparison (Noise Pollution (Regulation and Control) Rules, 2000: residential 55/45, commercial 65/55, industrial 75/70, silence zone 50/40 dB(A) day/night) switches on only if you enter a `calibration_offset_db`, and the result is then an *estimate*, not legal evidence. Check the current amended Rules before quoting limits in a report.
* The "character" labels (steady / fluctuating / intermittent) use simple L10-L90 cut-offs chosen by us; they are descriptive, not a standard.

## 5. Known limits (state these in the report)
* The `SONYC` column names are auto-detected from `annotations.csv` (`<id>_<name>_presence`); verify the printed class list on first run.
* UrbanSound8K has no "pure ambience" class, so "normal" is the five everyday classes in `config.yaml`.
* The classifier's confidence on sounds outside its 10 classes is unreliable (softmax is over-confident); the anomaly module is the second opinion, not a guarantee.
* Alerts are prompts for a human to review, not verdicts. No claim of safety-critical reliability.
* A-weighting is a digital IEC 61672 approximation at 22 050 Hz (not a class-1 meter).
* Datasets: UrbanSound8K is CC BY-NC; DataSEC/DataSED licences vary by version - record the version you use.

## 6. Layout
```
config.yaml            scripts/ (download, prepare, demo data, analyze)
src/preprocessing/     audio loading, windows, log-Mel, augmentation
src/classification/    CNN, datasets, training (UrbanSound8K, SONYC)
src/anomaly/           autoencoder, detector, training + threshold
src/noise_monitoring/  A-weighting, levels, relative pollution report
src/integration/       decision engine + end-to-end pipeline
src/evaluation/        metrics, robustness (SNR) experiment
app/streamlit_app.py   dashboard           tests/test_smoke.py
```
