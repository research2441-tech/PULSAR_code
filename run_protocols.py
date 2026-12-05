"""Pooled-split protocol (both models) and session-level oracle alignment (Cascade U-Net, five folds)."""
import run_experiments as R

for m in ("cascade", "pulsar"):
    print("pooled", m, R.run_pooled(m, epochs=25), flush=True)
for f in range(5):
    j = dict(group="oracle_session", id=f"oraclesess_cascade_f{f}_s0", model="cascade", fold=f, seed=0, cfg=dict(oracle="session"))
    print(j["id"], R.run_job(j), flush=True)
