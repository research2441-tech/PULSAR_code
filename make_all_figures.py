"""Regenerate every figure of the paper from the run files (after export_stats.py)."""
import json
import os
import subprocess
import sys

import pandas as pd

import analyze as A
import make_figures as MF

subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagram_arch.py"), "fig_arch.png"], check=True)
MF.fig_benchmark()
MF.fig_mechanism()
_, _, ps = A.main_tables()
key = {"PULSAR": "pulsar", "Cascade U-Net": "cascade", "U-Net-BiLSTM": "unetlstm", "Patch transformer": "transformer",
       "DCT-MLP": "dctmlp", "Band-pass proxy": "proxy"}
MF.fig_main({key[k]: v for k, v in ps.items()}, ["pulsar", "unetlstm", "cascade", "dctmlp", "transformer", "proxy"])
MF.fig_delay(pd.read_csv(os.path.join(A.OUT, "posthoc_calibration.csv")), order=("pulsar", "unetlstm", "cascade"))
MF.fig_entropy(pd.read_csv(os.path.join(A.OUT, "posthoc_entropy.csv")))
tb = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "tables.json"))
MF.fig_robust(pd.read_csv(os.path.join(A.OUT, "robustness_metrics.csv")), tb["sens"], tb["offsets"])
curves, shifts = MF.fig_lossshift()
json.dump(dict(curves=curves, shifts_ms=[k * 20 for k in shifts]), open("lossshift.json", "w"))
