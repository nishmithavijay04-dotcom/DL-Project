# FSD50K mixed-audio check

The test posts 15 clips to the same upload endpoint used by the React app. It uses two locally available gunshot effects, six background recordings and one generated impact. Each mix adds one effect at a known time. Local signal-to-noise ratio uses a 120 ms frame around the clean effect's strongest sample. The timestamp error uses that sample's position as the reference. The detected peak comes from the mixed recording.

| Gunfire review alerts | Regular windows | With a focused second pass |
| --- | ---: | ---: |
| Isolated effects detected | 2 of 2 | 2 of 2 |
| Effects detected over backgrounds | 0 of 6 | 3 of 6 |
| Gunfire alerts on controls | 0 of 7 | 0 of 7 |

The second pass recovered both +20 dB examples and the +8 dB traffic example. The three review clips were 1.2 seconds wide, with peak errors of 54 to 56 ms. The +8 dB rain example and both 0 dB examples still missed. The two isolated effects each produced one review entry instead of separate gunfire and explosion entries. Their full review windows are about 2.2 and 3.1 seconds wide, with peak errors of 61 ms and 54 ms.

The focused pass uses the same FSD50K checkpoint and per-class gunfire threshold. The mixed examples informed the change. As an additional spot check, both methods flagged the UrbanSound8K gunshot excerpt, and neither flagged the ESC-50 door knock as gunfire. These two dataset clips and the mixes are too few to estimate field recall, false alarm rates or onset accuracy. Dataset overlap with the pretrained models was not checked. [UrbanSound8K clip label](https://huggingface.co/datasets/MahiA/UrbanSound8K/blob/main/csv_files/test.csv) · [ESC-50 clip metadata](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv)

Run from the project directory with the original MP3 files and the two labeled WAV files in the audio directory. Omit `--field-check` to run the 15-clip stress test alone.

```powershell
python scripts/evaluate_fsd50k_mixes.py --audio-dir "$env:USERPROFILE/Downloads" --output reports/evaluation/fsd50k_mixed_audio.json --field-check
```

[Per-recording results](fsd50k_mixed_audio.json)
