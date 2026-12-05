"""Simulate the OFDM chest channel for all 53 BIDMC subjects and write the screening table."""
import os

import numpy as np
import pandas as pd

import radio_sim as rs

RAW = os.environ.get("BIDMC_DIR", "bidmc-ppg-and-respiration-dataset-1.0.0")
WORK = os.environ.get("PULSAR_WORK", "work")
os.makedirs(WORK, exist_ok=True)
rows = []
for sid in range(1, 54):
    rec = f"bidmc{sid:02d}"
    ppg, ecg, resp, meta = rs.load_record(RAW, rec)
    D = rs.simulate_subject(ppg, ecg, resp, sid)
    np.savez_compressed(os.path.join(WORK, f"{rec}.npz"), **D, age=meta.get("age", "NaN"), sex=meta.get("sex", "?"))
    rows.append((sid, meta.get("age"), meta.get("sex"), 60 / np.median(np.diff(D["rpeak"])), np.isfinite(D["lag"]).mean(),
                 1000 * np.nanmedian(D["lag"]), 1000 * np.nanstd(D["lag"]), 1000 * float(D["pep_s"]), float(D["snr"]), int(D["n_motion"])))
pd.DataFrame(rows, columns=["sid", "age", "sex", "hr", "valid_frac", "lag_med_ms", "lag_sd_ms", "pep_ms", "snr_db", "n_motion"]).to_csv(
    os.path.join(WORK, "subject_screen.csv"), index=False)
print("done")
