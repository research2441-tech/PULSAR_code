"""
robustness.py
Test-time stress tests: the subject-disjoint models of the main comparison are evaluated,
without retraining, on re-simulated radio channels with a fixed SNR or a fixed motion-burst
rate. Geometry, physiology and acquisition offsets are unchanged because motion and noise use
their own random streams in radio_sim.simulate_subject.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

import data as Dm
import radio_sim as rs
import train as T
from models import build

WORK = os.environ.get("PULSAR_WORK", "work")
RAW = os.environ.get("BIDMC_DIR", "bidmc-ppg-and-respiration-dataset-1.0.0")
OUT = os.path.join(WORK, "runs")
SNRS = (12, 16, 20, 24, 28)
MOTION = (0.0, 1.0, 2.0, 4.0)


def variants():
    return [f"_snr{v}" for v in SNRS] + [f"_mot{v:g}" for v in MOTION]


def build_variants():
    for sid in [s for f in Dm.subject_folds() for s in f]:
        rec = f"bidmc{sid:02d}"
        ppg, ecg, resp, meta = rs.load_record(RAW, rec)
        for v in SNRS:
            p = os.path.join(WORK, f"{rec}_snr{v}.npz")
            if not os.path.exists(p):
                np.savez_compressed(p, **rs.simulate_subject(ppg, ecg, resp, sid, snr_db=v))
        for v in MOTION:
            p = os.path.join(WORK, f"{rec}_mot{v:g}.npz")
            if not os.path.exists(p):
                np.savez_compressed(p, **rs.simulate_subject(ppg, ecg, resp, sid, motion_rate=v))


def evaluate(models=("pulsar", "cascade", "unetlstm", "transformer", "dctmlp")):
    folds = Dm.subject_folds()
    rows = []
    for m in models:
        for f in range(5):
            job = f"main_{m}_f{f}_s0"
            net = build(m, 16, Dm.T_IN)
            net.load_state_dict(torch.load(os.path.join(OUT, job + "_model.pt")))
            net.eval()
            cfg = dict(T.DEFAULT)
            for tag in variants():
                for s in folds[f]:
                    r, _ = T.evaluate_subject(net, m, s, WORK, cfg, tag=tag)
                    for x in r:
                        x.update(model=m, fold=f, variant=tag)
                    rows += r
            print(m, f, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "robustness_metrics.csv"), index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if "build" in sys.argv:
        build_variants()
    if "eval" in sys.argv:
        evaluate()
