"""Fast sanity checks. Run:  python -m pytest -q   (or: python tests/test_smoke.py)"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anomaly.autoencoder import ConvAutoencoder  # noqa: E402
from src.classification.cnn_model import SoundCNN  # noqa: E402
from src.integration.decision_engine import confirm_consecutive, decide  # noqa: E402
from src.integration.transients import GUNFIRE, review_impulses, transient_peaks  # noqa: E402
from src.noise_monitoring.pollution_analysis import loud_episodes  # noqa: E402
from src.noise_monitoring.sound_metrics import fast_max_level, interval_levels, leq, summarize_levels  # noqa: E402
from src.noise_monitoring.weighting import a_weighting_db, apply_a_weighting  # noqa: E402
from src.preprocessing.audio_loader import segment_windows  # noqa: E402
from src.preprocessing.spectrogram import LogMelExtractor  # noqa: E402

SR = 22050


def test_spectrogram_shape_and_range():
    ex = LogMelExtractor()
    spec = ex(torch.randn(2, SR * 4))
    assert spec.shape == (2, 1, 128, 345)
    assert 0.0 <= float(spec.min()) and float(spec.max()) <= 1.0
    assert float(ex(torch.zeros(1, SR * 4)).max()) == 0.0          # silence stays silent


def test_windows_cover_the_whole_file():
    y = np.random.randn(SR * 9).astype(np.float32)
    w, s, e = segment_windows(y, SR, 4.0, 2.0)
    assert w.shape[1] == SR * 4 and s[0] == 0 and e[-1] == len(y)
    w, s, e = segment_windows(y[:SR], SR, 4.0, 2.0)                  # shorter than one window
    assert len(w) == 1 and e[0] == SR


def test_impulse_review_merges_labels_and_preserves_separately_detected_peaks():
    y = np.zeros(4 * SR, dtype=np.float32)
    y[SR] = 1.0
    peaks = transient_peaks(y, SR) / SR
    assert peaks.tolist() == [1.0]
    gunfire = {"kind": "danger", "labels": [GUNFIRE], "start": 0.0, "end": 2.0, "text": "Gunfire"}
    explosion = {"kind": "danger", "labels": ["Explosion"], "start": 0.0, "end": 3.0, "text": "Explosion"}
    merged, = review_impulses([gunfire, explosion], peaks)
    assert merged["labels"] == ["Explosion", GUNFIRE]
    assert merged["peak_s"] == 1.0
    assert merged["end"] == 3.0
    assert "peak_s" not in review_impulses([gunfire], np.array([0.5, 1.0]))[0]
    assert len(review_impulses([{**gunfire, "peak_s": 1.0}, {**gunfire, "peak_s": 1.5}], peaks)) == 2


def test_classifier_accepts_any_length():
    m = SoundCNN(10).eval()
    assert m(torch.rand(2, 1, 128, 345)).shape == (2, 10)
    assert m(torch.rand(2, 1, 128, 862)).shape == (2, 10)


def test_autoencoder_has_a_real_bottleneck_and_exact_output_shape():
    ae = ConvAutoencoder().eval()
    x = torch.rand(2, 1, 128, 345)
    assert ae(x).shape == x.shape
    latent = ae.encode(x)
    assert latent.shape == (2, 8, 8, 22)
    assert latent[0].numel() < 0.05 * x[0].numel()                    # >20x compression


def test_a_weighting_matches_standard_values():
    f = [100, 1000, 4000]
    g = a_weighting_db(f, SR)
    assert abs(g[0] - (-19.1)) < 0.6 and abs(g[1]) < 0.2 and abs(g[2] - 1.0) < 0.6


def test_levels_behave_sensibly():
    t = np.arange(SR * 5) / SR
    quiet = 0.01 * np.sin(2 * np.pi * 1000 * t)
    loud = 10 * quiet
    lq = interval_levels(apply_a_weighting(quiet, SR), SR)[1]
    ll = interval_levels(apply_a_weighting(loud, SR), SR)[1]
    assert abs(np.mean(ll) - np.mean(lq) - 20.0) < 0.5               # 10x amplitude = +20 dB
    assert abs(leq(np.array([60.0, 60.0])) - 60.0) < 1e-6
    assert fast_max_level(apply_a_weighting(loud, SR), SR) > fast_max_level(apply_a_weighting(quiet, SR), SR)
    s = summarize_levels(ll, -10.0, None)
    assert s["mode"] == "relative_dBFS_A" and s["L10"] >= s["L50"] >= s["L90"]
    assert summarize_levels(ll, -10.0, 94.0)["mode"] == "estimated_dBA"


def test_loud_episode_detection():
    lev = np.array([40.0] * 10 + [60.0] * 3 + [40.0] * 5 + [62.0] * 2)
    ep = loud_episodes(lev, 1.0, 10.0)
    assert ep["n_episodes"] == 2 and ep["longest_episode_s"] == 3.0


def test_decision_engine():
    assert decide(["gun_shot"], False, False, ["gun_shot"])[0] == "KNOWN_EVENT_ALERT"
    assert decide([], True, False, ["gun_shot"])[0] == "UNKNOWN_EVENT_ALERT"
    assert decide(["dog_bark"], True, False, ["gun_shot"])[0] == "UNUSUAL_ACTIVITY"
    prim, flags = decide([], False, True, ["gun_shot"])
    assert prim == "LOUDNESS_ALERT" and flags == ["LOUDNESS_ALERT"]
    assert decide(["dog_bark"], False, False, ["gun_shot"])[0] == "NORMAL"
    assert confirm_consecutive(np.array([1, 1, 0, 1, 1, 1], bool), 2).tolist() == [False, True, False, False, True, True]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
