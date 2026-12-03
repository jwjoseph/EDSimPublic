# Checkpoint v0.1 (2026-12-02)

## Status
Working prototype. All three physician modes run end to end on synthetic data (28 days, about 4,000 patients). It has not yet been run on real historical data.

## Files
| file | purpose |
|---|---|
| `ed_sim.py` | Simulator: event-driven queue, 3 physician modes, MAE metrics, parameter sweep |
| `make_sample_data.py` | Generates the synthetic test history (not real patients) |
| `sample_history.csv` | 28-day synthetic history produced by the script above |
| `shifts_example.csv` | Example shift template (daily repeats, a weekday-specific shift, counts) |
| `README.md` | Input formats, options, outputs, calibration workflow |

## What's built
- **Inputs:** a patient history CSV (arrival, ed_entry, first_clinician, disposition, departure) and a shift CSV (time-of-day templates or one-off shifts, with counts and day filters). Columns can be renamed with `--column-map`.
- **Modes:**
  - `constant`: a fixed pickup rate.
  - `declining`: the rate falls linearly each hour, or follows an explicit per-hour schedule.
  - `dynamic`: a capped panel of active patients, with a minimum gap between pickups.
- **Time to disposition:** lognormal, exponential, fixed, empirical (drawn at random from history), or historical (each patient keeps their own time).
- **Outputs:**
  - `summary.json`: LOS MAE, bias and RMSE, mean and median LOS, door-to-provider MAE.
  - Per-patient comparison CSV.
  - Per-shift throughput.
  - Hourly census and waiting counts.
- **Calibration:** `--sweep` grid search with `--replications`, ranked by LOS MAE.

## Checks passed
- Constant mode: no physician picked up patients faster than the set rate (minimum gap was exactly 60/rate).
- Dynamic mode: the panel never went over `max_active`. The minimum gap between pickups was respected.
- No patient was seen before entering the ED. Sweeps and replications ran as expected.

## Modelling assumptions (to confirm)
1. Waiting-room time (arrival to ED entry) and disposition-to-departure time are replayed from history. Only the queue wait and the time to disposition are simulated.
2. The to-be-seen queue is first come, first served. Acuity is not modelled.
3. When several physicians are free, the one free earliest takes the patient. Ties go to the physician with the fewest active patients.
4. At the end of a shift, active patients are handed off and keep their sampled disposition time. The physician takes no new patients.
5. The simulation starts with an empty ED. Patients arriving in the first 24 hours are excluded from the metrics.
6. Patients never seen by the end of the simulation are reported but not scored.

## Open questions and next steps
- [ ] Run on real data and check the data-cleaning counts in `summary.json`.
- [ ] Confirm or change assumptions 2 (acuity) and 4 (handoffs).
- [ ] Sweep each mode and compare the best LOS MAE across modes.
- [ ] Possible additions: acuity-priority queue, time-to-disposition that depends on load, plots of the hourly census.

## Commands
See README.md, "Calibration and model comparison". The local-run walkthrough is in the chat of 2026-11-18.
