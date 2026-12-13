# Leakage-audited federated learning for intrusion detection in 6G-enabled networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25166665.svg)](https://doi.org/10.5281/zenodo.25166665)

Code, run manifests and run-level results for the article

> M.S. Alkoffash, A.A. Obeidat, E.S. Hanandeh, T.A. Al-Qablan, S. Thuneibat,
> *Leakage-audited federated learning for intrusion detection in 6G-enabled networks: a non-IID evaluation on 5G-NIDD*,
> submitted to ICT Express (2026).
>
> Software archive: https://doi.org/10.5281/zenodo.25166665

The repository lets anyone check every number in the paper against the run-level files, rebuild the figures,
and rerun the full study on a single Kaggle T4 GPU.

## Main findings

| | |
|---|---|
| Label conflicts | After excluding capture-position, sequence and attack-tool fields, **52.0%** of 5G-NIDD records (632,435 of 1,215,890) lie in feature-identical groups labelled both Benign and UDPFlood. |
| Audited corpus | 311,896 unique, label-consistent records; stratified 70/15/15 split; no feature vector crosses partitions. |
| Centralized MLP | 0.939 macro-F1, 98.9% accuracy (test, 10 seeds). |
| FedAvg vs FedProx | Under Dirichlet α = 0.1, FedAvg 0.604 (K = 5) and 0.591 (K = 10); FedProx +0.102 [0.017, 0.195] and +0.073 [0.012, 0.144]; Holm-adjusted p = 0.164 for both. No benefit at α = 0.5. |
| Reproducibility | Unchanged configurations reproduced exactly across two independent Kaggle sessions. |

## Repository layout

```
src/
  university_v5_engine.py                 final engine used for all reported results
  archive/university_v5_engine_session1.py  first-session engine (4-value μ grid), kept for transparency
scripts/
  make_figures.py                         rebuilds figures/ from results/final
results/
  final/                                  results reported in the paper (extended μ grid)
    v5_tune/        84 tuning runs; frozen_tuning.json holds the selected μ values
    v5_moderate/    K = 5,  α = 0.5   (FedAvg, FedProx, adaptive; seeds 401–410) + centralized reference
    v5_severe5/     K = 5,  α = 0.1
    v5_severe10/    K = 10, α = 0.1
    v5_audit/       18 validation-only leakage diagnostics
    v5_final/       aggregated tables: summary, paired_statistics, per_class, history, confusion_mean
    checkpoints.zip one JSON per run (config, seed, manifest, metrics, history)
  session1_grid4/                         first session (μ grid {1e-5, 3e-5, 1e-4, 1e-3}); same layout
  split_diagnostics/diagnose_output.txt   label-conflict counts and the three split designs
figures/                                  Figures 1–3 and S1–S2 (PNG 300 dpi + PDF)
docs/kaggle_run.md                        step-by-step instructions for Kaggle
```

Every `results.json` and `manifest.json` records the dataset SHA-256, the engine SHA-256, the split mode,
software versions and the GPU. Final runs: engine `2ec73a7e…52aed`, dataset `fa36f808…6ee59`
(see `SHA256SUMS` for full hashes).

## Data

5G-NIDD is **not** redistributed here. Download `Combined.csv` from IEEE DataPort:
<https://doi.org/10.21227/xtep-hv36> (Samarakoon et al., 2022). The engine refuses to run if the file's
SHA-256 differs from `fa36f80859585f474504ca69eb951a079b35145537976c86b00aae3aab46ee59`.

## Reproducing the study

Requirements: Python ≥ 3.11 and the packages in `requirements.txt`; an NVIDIA GPU for the training phases
(the `diagnose` phase runs on CPU).

```bash
E=src/university_v5_engine.py
CSV=/path/to/Combined.csv

# optional, CPU only, no training: label conflicts and split comparison (~1 h, dominated by the stratified-group split)
python $E --csv $CSV --out runs/v5_diag --phase diagnose

# full study in one command: tune -> confirm (3 scenarios) -> audit -> aggregate -> zip (about 3.3 h on a T4)
python $E --csv $CSV --out runs --phase all --split dedup

# resume after an interruption (finished runs are restored from checkpoints)
python $E --csv $CSV --out runs --phase all --split dedup --previous /path/to/earlier/runs
```

Individual phases (`tune`, `confirm --scenario {moderate,severe5,severe10}`, `audit`, `aggregate`) can also be
run separately; see `python $E --help` and `docs/kaggle_run.md`. A synthetic smoke test runs without the dataset:

```bash
python $E --smoke --phase all --out smoke_test
```

Rebuild the figures from the included results:

```bash
python scripts/make_figures.py
```

## Protocol summary

* Excluded fields: `Attack Tool`, `Label`, index, `Seq`, `Offset`, `SrcTCPBase`, `DstTCPBase`.
* Audit: hash all candidate features; drop hashes carrying more than one label; keep one record per hash;
  stratified 70/15/15 split (seed 2026).
* Preprocessing (median imputation, one-hot encoding, standardization, ANOVA top-30) fitted on training data only.
* Model: MLP 30→128→64→9, Adam 1e-3, batch 256, unweighted cross-entropy.
* Federated: Dirichlet label skew; 15 rounds × 2 local epochs; full participation; FedAvg, FedProx and an
  exploratory drift-adaptive variant; matched partitions and seeds.
* μ tuned on validation macro-F1 (seeds 201–203), frozen, then confirmatory test runs on seeds 401–410.
* Statistics: paired bootstrap (10,000 resamples), two-sided Wilcoxon signed-rank, Holm over six contrasts.

## Licence

Code: MIT (see `LICENSE`). Results, figures and documentation: CC BY 4.0.

## Citation

See `CITATION.cff`. Please also cite the 5G-NIDD dataset and its descriptor (Siriwardhana et al., IEEE Data
Descriptions, 2025).

## Funding

This work was supported by the Deanship of Scientific Research (DSR), King Abdulaziz University, Jeddah,
Saudi Arabia [grant number IPP: 1145-137-2026].

## Contact

Mahmud S. Alkoffash (corresponding author) — malkoffash@kau.edu.sa
Atef Ahmed Obeidat — dr.atefob@bau.edu.jo
