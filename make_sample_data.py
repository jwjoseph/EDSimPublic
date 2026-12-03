#!/usr/bin/env python3
"""Generate a SYNTHETIC ED history file for testing ed_sim.py (not real patient data)."""
import argparse

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--days", type=int, default=28)
p.add_argument("--out", default="sample_history.csv")
p.add_argument("--seed", type=int, default=7)
a = p.parse_args()
rng = np.random.default_rng(a.seed)

# Diurnal arrival rate (patients/hour), low overnight, peak late morning/afternoon.
hourly = np.array([3, 2.5, 2, 2, 2, 2.5, 3.5, 5, 7, 8.5, 9.5, 10, 10, 9.5, 9, 9, 8.5, 8, 7.5, 7, 6, 5, 4.5, 3.5])
start = pd.Timestamp("2025-01-06")
rows = []
for d in range(a.days):
    for h in range(24):
        n = rng.poisson(hourly[h] * (1.1 if (start + pd.Timedelta(days=d)).dayofweek == 0 else 1.0))
        for m in np.sort(rng.uniform(0, 60, n)):
            arr = start + pd.Timedelta(days=d, hours=h, minutes=float(m))
            busy = hourly[h] / hourly.max()
            wr = rng.lognormal(np.log(15 + 45 * busy), 0.6)          # waiting room
            tbs = rng.lognormal(np.log(10 + 40 * busy), 0.7)         # to-be-seen queue
            work = rng.lognormal(np.log(170), 0.65)                  # first clinician -> disposition
            admitted = rng.random() < 0.28
            leave = rng.lognormal(np.log(220 if admitted else 25), 0.7)  # boarding / discharge
            ed = arr + pd.Timedelta(minutes=wr)
            fc = ed + pd.Timedelta(minutes=tbs)
            dispo = fc + pd.Timedelta(minutes=work)
            dep = dispo + pd.Timedelta(minutes=leave)
            rows.append([arr, ed, fc, dispo, dep])

df = pd.DataFrame(rows, columns=["arrival", "ed_entry", "first_clinician", "disposition", "departure"])
df.insert(0, "patient_id", [f"P{i:06d}" for i in range(len(df))])
for c in df.columns[1:]:
    df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M")
df.to_csv(a.out, index=False)
print(f"Wrote {len(df)} synthetic patients over {a.days} days to {a.out}")
