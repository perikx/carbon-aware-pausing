# Analyses of the longer forecast archive

These scripts produce the results that the thesis added on 5 December 2026. They import the modules of this repository unchanged. Run them from the repository root.

## Inputs

| Name | Content |
|---|---|
| `OLD_ARCHIVE` | Forecast archive up to 27 November 2026: `prognose-archiv-2026-11-27.tar.gz`, 29,081,940 bytes, SHA-256 `6ae5dca84af312d34db4b5a4d5abac2cc83f95337afdc9b1f50cef387a7ea4d8`, unpacked. Use the folder `prognose-archiv/` of the bundle (it contains `manifest/` and `2026/`) |
| `NEW_ARCHIVE` | Forecast archive up to 5 December 2026: `prognose-archiv-2026-12-05.tar.gz`, 28,241,052 bytes, SHA-256 `7cd6bf6e9fd132513980b08ac271f334dd681a3ee4caea19e9d05578c26522d9`, unpacked. 1,054 hourly fetch runs, 13,840 payload files. Use its folder `prognose-archiv/` |
| `OLD_GENERATION` | `evidence/prognose-archiv-20261127/energy-charts/` |
| `NEW_GENERATION` | `analysen/data/energy-charts/`: Energy-Charts net generation up to 5 December 2026, 07:00 UTC. The first five files are identical to those in `OLD_GENERATION`. `public_power_2026-11-25.json` was downloaded again, because the old file ends on 27 November, and `public_power_2026-12-02.json` is new. `abruf.txt` records URL, time and SHA-256 of these two downloads |

The two archive bundles contain raw Electricity Maps forecasts and are not public. Examiners can get them on request.

## Commands

| Thesis item | Command | Output |
|---|---|---|
| Tables 7.8 and 7.9 | `python analysen/archiv_lang.py . OLD_ARCHIVE NEW_ARCHIVE OLD_GENERATION NEW_GENERATION OUT` | `start-pause-zerlegung.csv`, `archiv-lang.csv`, `archiv-lang.meta.json` |
| Thinned sample over all start hours (Table 7.9) | `python analysen/ausduennung.py . OLD_ARCHIVE NEW_ARCHIVE OLD_GENERATION NEW_GENERATION OUT` | `ausduennung.csv` |
| Dry run up to 5 December | `python -m prognose_archiv.nachspielen trockenlauf --ziel NEW_ARCHIVE --erzeugung NEW_GENERATION --aus OUT` | `trockenlauf.csv`, `trockenlauf-zusammenfassung.csv` |
| Share of release positions in which none of the four comparison runs pauses | `python analysen/nullpause.py OUT/trockenlauf.csv` | printed: 265 of 632 (41.9 %) up to 27 November, 382 of 816 (46.8 %) up to 5 December |
| Sensitivity to the transition parameter 2.52 kJ | `python analysen/sens_252.py . OLD_ARCHIVE OLD_GENERATION evidence/prognose-archiv-20261127/laeufe-nachgespielt.json OUT/sens-252.json` | `sens-252.json` |
| Gain of D over C per week, release cohorts, size of losses per job, forecast offset of plus or minus 50 g/kWh (Figure 7.5, Table 7.9 caption, Section 7.4.2) | `python analysen/zeitverlauf.py . OLD_ARCHIVE NEW_ARCHIVE OLD_GENERATION NEW_GENERATION OUT` | `wochen.csv`, `kohorten.csv`, `verluste.csv`, `versatz.csv`, `zeitverlauf.meta.json` |
| Historical replay without displays | `python analysen/headless.py . OUT/historisch-ohne-bildschirme.csv` | reads `research/data/ci_de_2018_2020_hourly.csv` |
| Table A.5: N and AR(1) columns | `python analysen/rang.py . OLD_ARCHIVE OLD_GENERATION` and `python analysen/rang_ar1.py . OLD_ARCHIVE OLD_GENERATION` | printed. Needs SciPy |

`analysen/ergebnisse/` contains the outputs of these commands as used in the thesis. `trockenlauf-bis-2026-12-05/` is the dry run on the archive up to 5 December; the dry run up to 27 November is in `evidence/prognose-archiv-20261127/`.

The scripts need Python 3.12 or later and NumPy. `rang.py` and `rang_ar1.py` also need SciPy. The bootstrap uses fixed seeds, so a rerun gives the same files.
