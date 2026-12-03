#!/usr/bin/env python3
"""
ed_sim.py - Discrete-event simulation of emergency department (ED) physician throughput.

Historical patients are replayed into a "to-be-seen" queue at the moment they
left the waiting room (ED entry). Physician agents, working the shifts listed
in a shift file, pick patients up from that queue (FIFO) and take a sampled
amount of time to reach a disposition decision. Each simulated patient then
keeps their own historical disposition-to-departure interval (boarding /
discharge time), so the simulated length of stay (LOS) can be compared
patient-by-patient with the historical LOS using Mean Absolute Error (MAE).

Physician pickup modes
----------------------
constant   Each physician picks up new patients at a fixed rate (patients/hour).
declining  The pickup rate falls each hour of the shift, either linearly
           (--rate, --decline-per-hour, --min-rate) or from an explicit
           per-hour schedule (--rate-schedule 3,2.5,2,1.5,...).
dynamic    Each physician starts the shift with an empty panel of actively
           managed patients and picks up patients (at most one every
           --min-gap-min minutes) until the panel holds --max-active patients;
           after that, a new patient is picked up only when an existing one is
           dispositioned.

Simulated LOS = (historical arrival -> ED entry)        [waiting room, replayed]
              + (simulated wait in to-be-seen queue)
              + (simulated time from pickup to disposition)
              + (historical disposition -> departure)   [replayed]

Run `python ed_sim.py --help` for all options; see README.md for file formats.
"""
from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Input loading
# --------------------------------------------------------------------------

REQUIRED_COLS = ["arrival", "ed_entry", "first_clinician", "disposition", "departure"]
DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def load_history(path: str, column_map: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Load historical patient timestamps and drop unusable rows.

    Expected columns (rename with column_map): patient_id (optional), arrival,
    ed_entry, first_clinician, disposition, departure.
    """
    df = pd.read_csv(path)
    if column_map:
        df = df.rename(columns={v: k for k, v in column_map.items()})
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"History file is missing columns {missing}. "
                         f"Found: {list(df.columns)}. Use --column-map to rename.")
    if "patient_id" not in df.columns:
        df["patient_id"] = np.arange(len(df))
    for c in REQUIRED_COLS:
        df[c] = pd.to_datetime(df[c], errors="coerce")

    n0 = len(df)
    report = {"rows_in_file": n0}
    # ED entry missing -> assume they went straight to the to-be-seen queue.
    df["ed_entry"] = df["ed_entry"].fillna(df["arrival"])
    keep = df[["arrival", "ed_entry", "disposition", "departure"]].notna().all(axis=1)
    report["dropped_missing_timestamps"] = int((~keep).sum())
    df = df[keep].copy()
    order_ok = (df["ed_entry"] >= df["arrival"]) & (df["disposition"] >= df["ed_entry"]) & \
               (df["departure"] >= df["disposition"])
    report["dropped_out_of_order_timestamps"] = int((~order_ok).sum())
    df = df[order_ok].sort_values(["ed_entry", "arrival"]).reset_index(drop=True)
    report["rows_used"] = len(df)
    return df, report


def _parse_days(spec) -> set[int]:
    if spec is None or (isinstance(spec, float) and math.isnan(spec)):
        return set(range(7))
    s = str(spec).strip().lower()
    if s in ("", "all", "daily", "*"):
        return set(range(7))
    if s == "weekdays":
        return {0, 1, 2, 3, 4}
    if s == "weekends":
        return {5, 6}
    out = set()
    for tok in s.replace(",", ";").split(";"):
        tok = tok.strip()[:3]
        if tok:
            if tok not in DAY_NAMES:
                raise SystemExit(f"Unrecognised day '{tok}' in shift file 'days' column.")
            out.add(DAY_NAMES.index(tok))
    return out


def load_shifts(path: str, window_start: pd.Timestamp, window_end: pd.Timestamp) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Expand the shift file into concrete physician shifts.

    Columns: start, duration_hours, count (optional, default 1),
             days (optional: all / weekdays / weekends / Mon;Wed;Fri),
             shift_name (optional).
    A start like "07:00" repeats on every matching day in the simulation
    window; a full datetime like "2024-03-01 07:00" is a one-off shift.
    """
    sdf = pd.read_csv(path, dtype=str)
    sdf.columns = [c.strip().lower() for c in sdf.columns]
    for c in ("start", "duration_hours"):
        if c not in sdf.columns:
            raise SystemExit(f"Shift file needs a '{c}' column. Found: {list(sdf.columns)}")
    shifts = []
    days = pd.date_range(window_start.normalize(), window_end.normalize(), freq="D")
    for i, row in sdf.iterrows():
        name = str(row.get("shift_name") or f"shift{i + 1}")
        dur = pd.Timedelta(hours=float(row["duration_hours"]))
        count = int(float(row["count"])) if "count" in sdf.columns and pd.notna(row.get("count")) else 1
        start_txt = str(row["start"]).strip()
        if len(start_txt) <= 5 and ":" in start_txt:  # time-of-day template
            hh, mm = (int(x) for x in start_txt.split(":"))
            dow = _parse_days(row.get("days"))
            starts = [d + pd.Timedelta(hours=hh, minutes=mm) for d in days if d.dayofweek in dow]
        else:
            starts = [pd.Timestamp(start_txt)]
        for st in starts:
            if st + dur < window_start or st > window_end:
                continue
            for k in range(count):
                shifts.append((f"{name}#{k + 1}@{st:%Y-%m-%d %H:%M}", st, st + dur))
    if not shifts:
        raise SystemExit("No physician shifts fall inside the simulation window.")
    return shifts


# --------------------------------------------------------------------------
# Model configuration
# --------------------------------------------------------------------------

@dataclass
class Config:
    mode: str = "constant"              # constant | declining | dynamic
    rate: float = 2.5                   # patients/hour (constant; initial for declining)
    decline_per_hour: float = 0.25      # declining: drop in rate per completed shift hour
    min_rate: float = 0.5               # declining: floor for the linear decline
    rate_schedule: list[float] | None = None  # declining: explicit per-hour rates
    max_active: int | None = None       # dynamic: panel size (also optional cap for other modes)
    min_gap_min: float = 10.0           # dynamic: minimum minutes between pickups
    stop_new_last_min: float = 0.0      # no new pickups in the last N minutes of a shift
    dispo_dist: str = "lognormal"       # lognormal | exponential | fixed | empirical | historical
    mean_dispo_min: float = 180.0       # mean pickup -> disposition time (minutes)
    dispo_cv: float = 0.75              # coefficient of variation (lognormal)
    seed: int = 1

    def validate(self):
        if self.mode not in ("constant", "declining", "dynamic"):
            raise SystemExit(f"Unknown mode {self.mode}")
        if self.mode == "dynamic" and not self.max_active:
            self.max_active = 6
        if self.mode != "dynamic" and self.rate <= 0 and not self.rate_schedule:
            raise SystemExit("--rate must be > 0")


class DispoSampler:
    """Samples pickup -> disposition durations (minutes)."""

    def __init__(self, cfg: Config, rng: np.random.Generator, empirical: np.ndarray | None):
        self.cfg, self.rng = cfg, rng
        self.empirical = empirical
        if cfg.dispo_dist == "empirical" and (empirical is None or len(empirical) == 0):
            raise SystemExit("Empirical disposition times need first_clinician timestamps in the history file.")
        if cfg.dispo_dist == "lognormal":
            s2 = math.log(1 + cfg.dispo_cv ** 2)
            self.mu, self.sigma = math.log(cfg.mean_dispo_min) - s2 / 2, math.sqrt(s2)

    def __call__(self) -> float:
        d = self.cfg.dispo_dist
        if d == "fixed":
            return self.cfg.mean_dispo_min
        if d == "exponential":
            return float(self.rng.exponential(self.cfg.mean_dispo_min))
        if d == "lognormal":
            return float(self.rng.lognormal(self.mu, self.sigma))
        if d == "empirical":
            return float(self.rng.choice(self.empirical))
        raise SystemExit(f"Unknown dispo distribution {d}")


@dataclass
class Physician:
    name: str
    start: float          # minutes from t0
    end: float
    cfg: Config
    on_duty: bool = False
    active: set = field(default_factory=set)
    next_pickup: float = 0.0
    n_seen: int = 0

    def rate_at(self, t: float) -> float:
        c = self.cfg
        if c.mode == "constant":
            return c.rate
        h = int((t - self.start) // 60)
        if c.rate_schedule:
            return c.rate_schedule[min(h, len(c.rate_schedule) - 1)]
        return max(c.min_rate, c.rate - c.decline_per_hour * h)

    def eligible_at(self) -> float:
        """Earliest time this physician may pick up a new patient (inf if not)."""
        c = self.cfg
        if not self.on_duty:
            return math.inf
        if c.max_active and len(self.active) >= c.max_active:
            return math.inf
        if self.next_pickup > self.end - c.stop_new_last_min:
            return math.inf
        return self.next_pickup

    def schedule_next(self, t: float):
        """Set next_pickup after a pickup at time t."""
        if self.cfg.mode == "dynamic":
            self.next_pickup = t + self.cfg.min_gap_min
            return
        r = self.rate_at(t)
        nxt = t + 60.0 / r if r > 0 else self.start + 60 * (int((t - self.start) // 60) + 1)
        # skip over hours with a zero rate (explicit schedules)
        while nxt < self.end and self.rate_at(nxt) <= 0:
            nxt = self.start + 60 * (int((nxt - self.start) // 60) + 1)
        self.next_pickup = nxt


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

READY, SHIFT_START, SHIFT_END, DISPO, WAKE = 0, 1, 2, 3, 4  # tie-break order at equal times


def simulate(hist: pd.DataFrame, shifts, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)
    t0 = hist["arrival"].min().normalize()
    to_min = lambda ts: (ts - t0).total_seconds() / 60.0

    empirical = None
    if "first_clinician" in hist and hist["first_clinician"].notna().any():
        e = (hist["disposition"] - hist["first_clinician"]).dt.total_seconds() / 60.0
        empirical = e[(e > 0) & e.notna()].to_numpy()
    own_work = None
    if cfg.dispo_dist == "historical":
        # each patient keeps their own historical first-clinician -> disposition time
        w = (hist["disposition"] - hist["first_clinician"]).dt.total_seconds() / 60.0
        own_work = w.where(w > 0).fillna(cfg.mean_dispo_min).to_numpy()
        sample_dispo = None
    else:
        sample_dispo = DispoSampler(cfg, rng, empirical)

    ready = ((hist["ed_entry"] - t0).dt.total_seconds() / 60.0).to_numpy()
    n = len(hist)
    pickup_t = np.full(n, np.nan)
    dispo_t = np.full(n, np.nan)
    seen_by = np.empty(n, dtype=object)

    docs = [Physician(name, to_min(s), to_min(e), cfg) for name, s, e in shifts]
    seq = itertools.count()
    ev: list = []
    push = lambda t, kind, a: heapq.heappush(ev, (t, kind, next(seq), a))
    for i, t in enumerate(ready):
        push(t, READY, i)
    for d in docs:
        push(d.start, SHIFT_START, d)
        push(d.end, SHIFT_END, d)

    queue: deque[int] = deque()
    on_duty: list[Physician] = []

    def assign(t: float):
        while queue:
            best, best_key = None, None
            for d in on_duty:
                e = d.eligible_at()
                if e <= t + 1e-9:
                    key = (e, len(d.active), d.start)
                    if best_key is None or key < best_key:
                        best, best_key = d, key
            if best is None:
                return
            i = queue.popleft()
            pickup_t[i] = t
            dt = own_work[i] if own_work is not None else sample_dispo()
            dispo_t[i] = t + dt
            seen_by[i] = best.name
            best.active.add(i)
            best.n_seen += 1
            push(t + dt, DISPO, (best, i))
            best.schedule_next(t)
            if best.next_pickup < best.end:
                push(best.next_pickup, WAKE, best)

    while ev:
        t, kind, _, a = heapq.heappop(ev)
        if kind == READY:
            queue.append(a)
        elif kind == SHIFT_START:
            a.on_duty, a.next_pickup = True, t
            on_duty.append(a)
        elif kind == SHIFT_END:
            # Remaining patients are handed off and still reach disposition at
            # their sampled time; the physician takes no new patients.
            a.on_duty = False
            on_duty.remove(a)
        elif kind == DISPO:
            a[0].active.discard(a[1])
        assign(t)

    out = hist.copy()
    to_ts = lambda m: t0 + pd.to_timedelta(m, unit="min")
    out["sim_first_clinician"] = to_ts(pickup_t)
    out["sim_disposition"] = to_ts(dispo_t)
    out["sim_departure"] = out["sim_disposition"] + (out["departure"] - out["disposition"])
    out["sim_seen_by"] = seen_by
    mins = lambda s: s.dt.total_seconds() / 60.0
    out["hist_los_min"] = mins(out["departure"] - out["arrival"])
    out["sim_los_min"] = mins(out["sim_departure"] - out["arrival"])
    out["hist_door_to_provider_min"] = mins(out["first_clinician"] - out["arrival"])
    out["sim_door_to_provider_min"] = mins(out["sim_first_clinician"] - out["arrival"])
    out["los_error_min"] = out["sim_los_min"] - out["hist_los_min"]

    doc_df = pd.DataFrame([{
        "physician_shift": d.name, "start": to_ts(d.start), "end": to_ts(d.end),
        "hours": (d.end - d.start) / 60, "patients_seen": d.n_seen,
        "patients_per_hour": d.n_seen / ((d.end - d.start) / 60),
    } for d in docs])
    return out, doc_df


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def summarize(out: pd.DataFrame, warmup_hours: float = 0.0) -> dict:
    t_start = out["arrival"].min() + pd.Timedelta(hours=warmup_hours)
    in_window = out["arrival"] >= t_start
    seen = out["sim_departure"].notna()
    m = out[in_window & seen]
    err = m["los_error_min"]
    d2p = (m["sim_door_to_provider_min"] - m["hist_door_to_provider_min"]).dropna()
    return {
        "patients_scored": int(len(m)),
        "patients_excluded_warmup": int((~in_window).sum()),
        "patients_never_seen_in_sim": int((in_window & ~seen).sum()),
        "MAE_LOS_min": round(float(err.abs().mean()), 2) if len(m) else None,
        "MAE_LOS_hours": round(float(err.abs().mean()) / 60, 3) if len(m) else None,
        "bias_LOS_min (sim - hist)": round(float(err.mean()), 2) if len(m) else None,
        "RMSE_LOS_min": round(float(np.sqrt((err ** 2).mean())), 2) if len(m) else None,
        "hist_mean_LOS_min": round(float(m["hist_los_min"].mean()), 1) if len(m) else None,
        "sim_mean_LOS_min": round(float(m["sim_los_min"].mean()), 1) if len(m) else None,
        "hist_median_LOS_min": round(float(m["hist_los_min"].median()), 1) if len(m) else None,
        "sim_median_LOS_min": round(float(m["sim_los_min"].median()), 1) if len(m) else None,
        "MAE_door_to_provider_min": round(float(d2p.abs().mean()), 2) if len(d2p) else None,
    }


def hourly_census(out: pd.DataFrame) -> pd.DataFrame:
    """Patients physically in the ED at the top of each hour, historical vs simulated."""
    grid = pd.date_range(out["arrival"].min().floor("h"), out["departure"].max().ceil("h"), freq="h")
    g = grid.values
    arr = np.sort(out["arrival"].values)
    hist_dep = np.sort(out["departure"].values)
    sim_dep = np.sort(out["sim_departure"].dropna().values)
    n_arr = np.searchsorted(arr, g, side="right")
    return pd.DataFrame({
        "hour": grid,
        "hist_census": n_arr - np.searchsorted(hist_dep, g, side="right"),
        # patients never seen in the simulation have no departure, so they stay in the census
        "sim_census": n_arr - np.searchsorted(sim_dep, g, side="right"),
        "hist_waiting_to_be_seen": _count_between(out["ed_entry"], out["first_clinician"], g),
        "sim_waiting_to_be_seen": _count_between(out["ed_entry"], out["sim_first_clinician"], g),
    })


def _count_between(start: pd.Series, end: pd.Series, g: np.ndarray) -> np.ndarray:
    s = np.sort(start.values)
    e = end.fillna(pd.Timestamp.max).values
    e = np.sort(e)
    return np.searchsorted(s, g, side="right") - np.searchsorted(e, g, side="right")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--history", required=True, help="CSV of historical patient timestamps")
    p.add_argument("--shifts", required=True, help="CSV of physician shifts")
    p.add_argument("--out", default="sim_output", help="Output directory")
    p.add_argument("--mode", choices=["constant", "declining", "dynamic"], default="constant")
    p.add_argument("--rate", type=float, default=2.5, help="Patients/hour (constant) or starting rate (declining)")
    p.add_argument("--decline-per-hour", type=float, default=0.25)
    p.add_argument("--min-rate", type=float, default=0.5)
    p.add_argument("--rate-schedule", type=str, default=None, help="Comma-separated per-hour rates, e.g. 3,2.5,2,1.5")
    p.add_argument("--max-active", type=int, default=None, help="Dynamic mode panel size (optional cap in other modes)")
    p.add_argument("--min-gap-min", type=float, default=10.0, help="Dynamic mode: minimum minutes between pickups")
    p.add_argument("--stop-new-last-min", type=float, default=0.0, help="No new pickups in the last N minutes of a shift")
    p.add_argument("--dispo-dist", choices=["lognormal", "exponential", "fixed", "empirical", "historical"], default="lognormal")
    p.add_argument("--mean-dispo-min", type=float, default=180.0, help="Mean time from pickup to disposition (minutes)")
    p.add_argument("--dispo-cv", type=float, default=0.75)
    p.add_argument("--warmup-hours", type=float, default=24.0, help="Exclude patients arriving in the first N hours from metrics")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--replications", type=int, default=1, help="Runs with different seeds; MAE is averaged")
    p.add_argument("--sweep", action="append", default=[],
                   help="Grid search, e.g. --sweep rate=2,2.5,3 --sweep mean_dispo_min=150,180")
    p.add_argument("--column-map", type=str, default=None,
                   help="Rename history columns, e.g. arrival=ArrivalDT,departure=DepartDT")
    return p


def config_from_args(a) -> Config:
    return Config(
        mode=a.mode, rate=a.rate, decline_per_hour=a.decline_per_hour, min_rate=a.min_rate,
        rate_schedule=[float(x) for x in a.rate_schedule.split(",")] if a.rate_schedule else None,
        max_active=a.max_active, min_gap_min=a.min_gap_min, stop_new_last_min=a.stop_new_last_min,
        dispo_dist=a.dispo_dist, mean_dispo_min=a.mean_dispo_min, dispo_cv=a.dispo_cv, seed=a.seed)


def run_replicated(hist, shifts, cfg: Config, reps: int, warmup: float):
    summaries, last = [], None
    for r in range(reps):
        c = Config(**{**cfg.__dict__, "seed": cfg.seed + r})
        out, docs = simulate(hist, shifts, c)
        summaries.append(summarize(out, warmup))
        last = (out, docs)
    s = dict(summaries[-1])
    if reps > 1:
        maes = [x["MAE_LOS_min"] for x in summaries]
        s["MAE_LOS_min"] = round(float(np.mean(maes)), 2)
        s["MAE_LOS_hours"] = round(s["MAE_LOS_min"] / 60, 3)
        s["MAE_LOS_min_sd_across_reps"] = round(float(np.std(maes, ddof=1)), 2)
        s["replications"] = reps
    return s, last


def main(argv=None):
    a = build_parser().parse_args(argv)
    cmap = dict(kv.split("=", 1) for kv in a.column_map.split(",")) if a.column_map else None
    hist, load_report = load_history(a.history, cmap)
    window_end = hist["ed_entry"].max() + pd.Timedelta(days=2)
    shifts = load_shifts(a.shifts, hist["arrival"].min().normalize() - pd.Timedelta(days=1), window_end)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    base = config_from_args(a)
    print(f"Loaded {load_report['rows_used']} patients ({load_report}); {len(shifts)} physician shifts.")

    if a.sweep:
        grid = {}
        for s in a.sweep:
            k, vals = s.split("=", 1)
            k = k.replace("-", "_")
            if not hasattr(base, k):
                raise SystemExit(f"Unknown sweep parameter {k}")
            cast = str if k in ("mode", "dispo_dist") else int if k in ("max_active", "seed") else float
            grid[k] = [cast(v) for v in vals.split(",")]
        rows = []
        for combo in itertools.product(*grid.values()):
            params = dict(zip(grid.keys(), combo))
            cfg = Config(**{**base.__dict__, **params})
            s, _ = run_replicated(hist, shifts, cfg, a.replications, a.warmup_hours)
            rows.append({**params, **s})
            print(params, "-> MAE LOS", s["MAE_LOS_min"], "min")
        res = pd.DataFrame(rows).sort_values("MAE_LOS_min")
        res.to_csv(outdir / "sweep_results.csv", index=False)
        print("\nBest settings:\n", res.head(5).to_string(index=False))
        return res

    summary, (out, docs) = run_replicated(hist, shifts, base, a.replications, a.warmup_hours)
    summary = {"config": base.__dict__, "data": load_report, **summary}
    out.to_csv(outdir / "patients_sim_vs_hist.csv", index=False)
    docs.to_csv(outdir / "physician_shifts.csv", index=False)
    hourly_census(out).to_csv(outdir / "hourly_census.csv", index=False)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("config", "data")}, indent=2))
    print(f"\nWrote results to {outdir}/")
    return summary


if __name__ == "__main__":
    main()
