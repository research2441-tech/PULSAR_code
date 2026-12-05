# PULSAR: reference-free radio-to-PPG translation with latent pulse-transit alignment

Code for the manuscript *Reference-Free Translation of OFDM Channel Responses into Photoplethysmograms with Latent Pulse-Transit Alignment and Deployment-Faithful Evaluation*.

All files sit in one folder. Every number and figure in the paper is produced by these scripts from the public BIDMC PPG and Respiration dataset with fixed seeds.

## Requirements

Python 3.10 or later and the packages in `requirements.txt` (PyTorch CPU build is enough; the experiments in the paper ran on 2 CPU cores).

```
pip install -r requirements.txt
```

## Data

Download the BIDMC PPG and Respiration dataset (v1.0.0) from PhysioNet and point `BIDMC_DIR` to the folder that holds `bidmc01.hea`, `bidmc01.dat`, ... Set `PULSAR_WORK` to an empty working folder for the simulated channels, models and results.

```
export BIDMC_DIR=/path/to/bidmc-ppg-and-respiration-dataset-1.0.0
export PULSAR_WORK=/path/to/work
```

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Simulate OFDM channels for 53 subjects | `python build_benchmark.py` | `bidmcNN.npz`, `subject_screen.csv` |
| 2. Train and evaluate all models (subject-disjoint 5-fold) | `python run_experiments.py 0 2` and `python run_experiments.py 1 2` (two workers) | `runs/*_metrics.csv`, `*_lags.csv`, `*_model.pt`, `*_info.json` |
| 3. Pooled and session-oracle protocols | `python run_protocols.py` | `runs/pooled_*`, `runs/oraclesess_*` |
| 4. Test-time robustness (SNR, motion) | `python robustness.py build eval` | `runs/robustness_metrics.csv` |
| 5. Delay fidelity, enrollment calibration, entropy | `python posthoc.py` | `runs/posthoc_*.csv` |
| 6. Statistics and tables | `python export_stats.py <outdir>` then `python covariates.py <outdir>` | `stats.json`, `tables.json` (subject-level covariate table added by the second script) |
| 7. Figures | `python make_all_figures.py <outdir>/tables.json` | `fig_*.png`, `lossshift.json` |

## Files

| File | Content |
|---|---|
| `radio_sim.py` | BIDMC loader, R-peak and PPG-foot detection, chest displacement model, OFDM channel simulator, reference-free sanitisation |
| `data.py` | subject folds, windowing, augmentation applied after partitioning |
| `models.py` | PULSAR (complex encoder, onset head, lag distribution, foot-anchored synthesis) and the comparison models |
| `softdtw.py` | band-limited soft-DTW divergence with exact banded backward pass (numba) |
| `train.py` | losses, training loop with early stopping, subject-level evaluation, oracle alignment protocols |
| `metrics.py` | waveform, fiducial-timing and heart-rate metrics |
| `run_experiments.py` | job queue for every experiment, pooled protocol |
| `robustness.py` | channel re-simulation at fixed SNR or motion rate and re-evaluation |
| `posthoc.py` | delay fidelity, enrollment calibration, entropy risk-coverage |
| `analyze.py` | subject-level aggregation, bootstrap CIs, Wilcoxon with Holm correction, rank-biserial effect sizes, ICC |
| `export_stats.py` | all numbers used in the manuscript |
| `covariates.py` | subject-level error analysis (Spearman, Holm) |
| `make_figures.py`, `diagram_arch.py` | figures |

## Notes

* The radio channel is simulated; PPG, ECG and respiration are real recordings. See the Limitations section of the paper.
* Training uses no reference-based alignment; the reference PPG enters only the loss. The oracle protocols exist only to measure their optimism.
* Subject 3 is excluded before training because fewer than 85 % of its R-peaks can be associated with a PPG foot.

## Licence of data

BIDMC is distributed by PhysioNet under its own licence; it is not redistributed here.
