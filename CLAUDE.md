# CLAUDE.md — /data6/Users/snuintern2/BDT

This repo holds three subprojects. The live one is the **ML fake-rate study**.
The H→ZZ→4μ BDT at the bottom is finished.

## The ML fake-rate study: one goal, four places

Goal: replace the binned `(conePt, |eta|)` muon fake-rate map with an ML fake factor
that transfers better from QCD to ttbar and DY, written up as a methods paper.

| where | role | read |
|---|---|---|
| `BDT/neuralff/` | neural fake factor, closures, data validation (the main thread) | `neuralff/CLAUDE.md` |
| `BDT/fakeflavor/` | skims the `fake` MakeTree trees into `fakeflavor/data/ntuples_<tag>/` parquets; flavour BDT | `fakeflavor/README.md`, `fakeflavor/RESULTS.md` |
| `/data6/Users/snuintern2/fake/Tools/` | binned FR maps and the matrix-method background (the baseline) | `fake/Tools/CLAUDE.md` |
| `/data6/Users/snuintern2/hi/track/` | muon-in-jet and flavour studies (`track.cc`, `muid.cc`) | `hi/track/TODO.md`, `hi/track/Tools/CLAUDE.md` |

The analyzers (`fake.cc`, `elecfake.cc`, `closnff.cc`, `bkg.cc`, `track.cc`, `muid.cc`) are in
`/data6/Users/snuintern2/folder/sknano/new/SKNanoAnalyzer/Analyzers/src/`.

## Environment

- venv `/data6/Users/snuintern2/BDT/.venv-fakeflavor/bin/python` (python 3.9, torch 2.4.1, xgboost 2.1.4). Run modules from this directory: `$V -m neuralff.<module>`, `$V -m fakeflavor.<module>`. Scratchpad scripts that import them need `PYTHONPATH=/data6/Users/snuintern2/BDT`.
- Training runs on ai-tamsa1, one model per GPU (`CUDA_VISIBLE_DEVICES=N`).
- `src/utils.py` (`SEED`, `get_logger`, `load_yaml`, `detect_gpu`) is shared by every subproject. `detect_gpu` always returns True.

## Conventions (all subprojects)

- Use `pathlib.Path` for paths and parquet for intermediates. The seed is 42 everywhere.
- Log with `logging` and never `print()` in `src/`. Save plots as PNG at 300 dpi and never call `plt.show()`.

## H→ZZ→4μ BDT (finished)

- Production model `bdt_v5_run2.json` (README puts it in `data/models/`, but on 2026-11-24 it was in neither `data/models/`, SKNanoAnalyzer nor `Higgs/`), trained and evaluated on official CMS Run 2 / 2018 MC (no Delphes anywhere in v5). AUC 0.926, |r| = 0.091. It gives +33% Asimov Z over the matched-selection cut-based analysis (window 120–130 GeV). History and iterations are in `README.md`.
- 23 features in `src/features.py::FEATURES`. The SR cut m4ℓ ∈ [105, 140] GeV is applied at train **and** evaluation time (`src/evaluate.py` reads `train.signal_region` from `config/selection.yaml`).
- `config/samples.yaml` is gitignored (machine paths). The template is `config/samples.yaml.example`. Never remove or commit the real one.
- The BDT is invariant to `lumi_fb` and σ, because `build_train_weight` renormalizes each class to mean 1. Use `np.sign(genWeight)` for negative weights.
