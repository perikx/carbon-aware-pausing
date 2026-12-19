# carbon-aware-pausing

Code, tests and measurement data for the bachelor thesis on carbon-aware pausing of GPU training jobs in Kubernetes (University of Stuttgart, IAAS).

A training job runs under an absolute deadline. A controller pauses the job only after the application confirms a durable checkpoint, and resumes it in hours with a lower forecast carbon intensity. The repository contains the controller, the training jobs, the energy measurement, the trace replay, the forecast archive evaluation, and the October and November GPU evidence listed below.

## Layout

| Path | Content |
|---|---|
| `m1/` | Kubernetes controller M1: checkpoint protocol, state machine, carbon policy (`m1/carbon.py`), GPU orchestration |
| `workload/` | Training jobs: ResNet-18 on CIFAR-10, GPT-2 (124M) on WikiText-103, forecast client |
| `uebung/` | Node setup (k3s, NVIDIA runtime), run scripts for the GPU machine, measurement and evaluation (`uebung/messung/`) |
| `analysen/` | Analyses of the longer forecast archive up to 5 December 2026, with their inputs and outputs. See `analysen/README.md` |
| `replay/` | Trace replay over German hourly carbon intensity 2018 to 2020 (`replay/trace_replay.py`), result tables |
| `prognose_archiv/` | Hourly forecast archive (`archiv.py`), forecast error evaluation (`auswerten.py`), replay with archived forecasts and controller dry run (`nachspielen.py`) |
| `prototype/` | Analytical scheduler model used by the replay tests |
| `research/data/` | Hourly carbon-intensity proxy for Germany 2018 to 2020 with its metadata |
| `evidence/` | Raw and derived data of all runs, see below. `evidence/SHA256SUMS` lists a checksum for every data file |
| `tests*/` | Unit and integration tests. None of them needs a GPU |
| `Dockerfile.m1`, `Dockerfile.m1.gpu`, `requirements-m1-gpu.lock` | Container images for the controller and the GPU training pods |

## Measurement data

The October and November GPU runs archived here used one machine: NVIDIA GeForce RTX 5090 (driver 615.71.09), Intel Core Ultra 9 285K, Ubuntu 26.04, single-node k3s. The GPU board was sampled through NVML every 0.2 s. From 10 November 2026, a Plugwise plug (1 s interval) also measured the whole machine at the wall socket.

| Folder | Run | Content |
|---|---|---|
| `uni-rtx5090-20261008/` | 8 October 2026 | Measurement pilot: five M1 pilot series (7 cases each), idle and full load. `ba-uni-ergebnis-20261008-122610.tar.gz` is an aborted earlier attempt |
| `uni-rtx5090-20261016/` | 16 October 2026 | ResNet-18, 90 min with three fixed 600 s pauses, two pilot series. `messung-korrigiert.json` and `training-korrigiert.json` are the corrected evaluation |
| `uni-rtx5090-20261016-124639/` | 16 October 2026 | Run archive of the same run with the raw 0.2 s traces |
| `uni-rtx5090-20261106-162631/` | 6 November 2026 | ResNet-18 three-arm comparison with real forecasts (immediate start, start only, pausing policy), 12 h budget |
| `uni-rtx5090-20261110-164104/` | 10 November 2026 | Same comparison, first run with wall-socket measurement |
| `uni-rtx5090-20261112-125613/` | 12 November 2026 | GPT-2, 60 min with three fixed pauses |
| `uni-rtx5090-20261112-171342/` | 12 to 14 November 2026 | ResNet-18 comparison with real forecasts, 22 h budget, wall-socket measurement. Split into three parts because of the file size limit |
| `uni-rtx5090-20261114-153328/` | 14 to 16 November 2026 | GPT-2 comparison with real forecasts, 22 h budget |
| `uni-rtx5090-20261119-190740/` | 19 to 20 November 2026 | ResNet-18 functional test with a given synthetic forecast, which makes the policy pause once. `training-neu.json` is the evaluation with the corrected training evaluation |
| `plugwise-wasserkocher-20261112/` | 12 November 2026 | Plausibility check of the plug with a kettle (resistive load) |
| `prognose-archiv-20261127/` | 22 October to 27 November 2026 | Results derived from the forecast archive: replay grid (`raster.csv`), forecast error, hourly proxy intensity (`realisiert.csv`), controller dry run, replay of the real runs. The raw archive is not part of this repository, see below |
| `uni-vergleich-20261029-local/` | 29 October 2026 | Test logs of the code state used for the comparison runs |
| `m1/`, `f5/` | October 2026 | Summaries of the M1 process proof and of the pilot acceptance runs |

Unpack an archive into a new directory outside the repository:

```sh
mkdir -p /tmp/run
tar -xzf evidence/uni-rtx5090-20261016-124639/ba-uni-ergebnis-20261016-124639.tar.gz -C /tmp/run
cat evidence/uni-rtx5090-20261112-171342/*.part-* | tar -xz -C /tmp/run
```

Each run folder contains `samples.jsonl` (NVML samples), `marks.jsonl` (phase marks), `wand.jsonl` (wall socket, from 10 November), `training/` (event logs, checkpoint checksums, exact comparison of resumed and uninterrupted runs) and `serien/` (M1 pilot series, if any).

Evaluate a run:

```sh
python uebung/messung/auswerten.py /tmp/run/ba-uni-lauf-20261016-124639
python uebung/messung/training_auswerten.py /tmp/run/ba-uni-lauf-20261016-124639
python uebung/messung/wand_auswerten.py /tmp/run/ba-uni-lauf-20261112-171342
```

The scripts write `messung.json`, `training.json`, `wand.json` and `zusammenfassung.md` into the run folder, so run them on an unpacked copy. They need Python 3.12 or later and no other packages.

`training_auswerten.py` prints the GPU transition energy with two tail windows. "Übergang mit Nachlauf" counts the first 30 s after the process exit. "Übergang mit ganzer Pause" counts the whole fixed pause. Expected output (median of the three pauses):

| Run | 30 s tail | Whole pause | Thesis |
|---|---|---|---|
| 16 October 2026, ResNet-18, 600 s pauses | 1,286.9 J | 1,222.2 J (1,114.3 to 1,327.7 J) | Table 7.4: 1,222 J; Section 7.2.1: 1.29 kJ |
| 12 November 2026, GPT-2, 600 s pauses | 1,630.9 J | 1,601.9 J (1,327.4 to 1,610.8 J) | Table A.1: 1,602 J; Section 7.2.1: 1.63 kJ |
| 19 November 2026, functional test, 2 h pause | 1,479.7 J | not used | Section 7.2.1: 1.48 kJ |

## Thesis tables and figures

The separate live-forecast test on an RTX 3080 supplies Table 7.1. See Appendix B.2 and the reproduction supplement. Its archive is not included here.

| Thesis item | Source |
|---|---|
| Tables 7.2 to 7.5, A.1, A.2 and A.8 | `auswerten.py` and `training_auswerten.py` on the run archives, see above |
| Tables 7.6 and 7.11 | Run summaries (`messung.json`, `training.json`, `wand.json`) of the runs from 10 November 2026, from `auswerten.py`, `training_auswerten.py` and `wand_auswerten.py`. Section 6.5 of the thesis defines the weighting with the carbon intensity |
| Tables 7.7, 7.8 and A.3 | `replay/ergebnisse/replay.csv`, written by `python -m replay.trace_replay --out OUT`. `python -m replay.tabellen OUT` prints the tables |
| Tables 7.9, 7.10, 7.12, A.4 to A.7, A.9, A.10 and Figures 7.4 and 7.5 | Forecast archive: `evidence/prognose-archiv-20261127/` and `analysen/`. `analysen/README.md` gives the command for each result |

## Tests

The suites `tests_workload`, `tests_m1`, `tests_gpu` and `tests_audit` need PyTorch 2.10.0 (the CPU build is sufficient). `tests_prognose`, `tests_replay` and `tests_workload` need NumPy and pandas. The suites `tests` and `tests_messung` use only the standard library. `tests_gpu` needs Python 3.13.5, because the M1 validator accepts only the pinned runtime profile of the GPU machine. The other suites pass with Python 3.12.

```sh
for d in tests tests_m1 tests_messung tests_gpu tests_prognose tests_replay tests_workload tests_audit; do
  PYTHONPATH=. python -m unittest discover -s "$d"
done
```

The suites `tests_m1`, `tests_gpu` and `tests_messung` use Linux interfaces (`fcntl`, `/proc`) and therefore run on Linux only.

## Changes to the raw data

The run archives in this repository differ from the archives written on the GPU machine in these points only:

- The Linux user name is replaced by `user`, and the public IP address of the machine by `192.0.2.1`. Tar owner names are `user`.
- The folders `training/forecasts/` (raw Electricity Maps forecasts fetched by the controller) are removed.
- The forecast values are removed from `training/*/carbon-state.json`, from the `carbon_decision` events in `training/*/events.jsonl` and from `training/schnelltest/forecast.json`. The decisions, their reasons, the emission estimates and the provenance of each forecast (file name and SHA-256) are kept.
- `prognose-archiv-20261127/realisiert.csv` keeps only the proxy column.

The evaluation scripts in `uebung/messung/` give the same output for the original and the changed archives.

## Data that is not in this repository

- The raw forecast archive (hourly responses of Electricity Maps, Energy-Charts, ENTSO-E and Corrently) and all Electricity Maps values.
- Model weights and datasets. `workload/gpt2_daten.py` downloads GPT-2 (Modified MIT License, OpenAI) and WikiText-103 (CC BY-SA). ResNet-18 trains from scratch on CIFAR-10.

## License

The code is licensed under the MIT License, see `LICENSE`. The measurement data of the GPU runs in `evidence/` are licensed under CC BY 4.0. Third-party data (Energy-Charts generation data, the carbon-intensity inputs in `research/data/`) are subject to the terms of their sources.
