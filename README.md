# ED throughput simulator

`ed_sim.py` replays historical ED patients into a to-be-seen queue and lets physician agents (from a shift file) pick them up under one of three models. It then compares simulated and historical length of stay (LOS) patient by patient using Mean Absolute Error (MAE).

Requires Python 3.9+ with `pandas` and `numpy`.

## Quick start

```bash
python make_sample_data.py                      # synthetic test data -> sample_history.csv
python ed_sim.py --history sample_history.csv --shifts shifts_example.csv \
                 --mode constant --rate 2.0 --mean-dispo-min 170 --out out_constant
```

## Input 1: patient history (CSV)

| column | meaning |
|---|---|
| `patient_id` | optional |
| `arrival` | arrival date/time |
| `ed_entry` | left the waiting room and entered the ED (joins the to-be-seen queue) |
| `first_clinician` | first clinician encounter |
| `disposition` | disposition decision |
| `departure` | left the ED |

Any format pandas can parse works (e.g. `2025-01-06 14:32`). If your column names differ, use `--column-map arrival=ArrivalDT,ed_entry=RoomedDT,...`. Rows with missing arrival, disposition or departure, or with out-of-order timestamps, are dropped and counted in `summary.json`. If `ed_entry` is missing, the arrival time is used.

## Input 2: physician shifts (CSV)

```csv
shift_name,start,duration_hours,count,days
day,07:00,10,2,all
overnight,23:00,8,1,all
extra_monday,09:00,8,1,Mon
one_off_surge,2025-01-20 12:00,6,1,
```

* `start` as `HH:MM` repeats on every matching day in the data window. A full date and time is a one-off shift.
* `count` sets how many physicians work that shift (default 1).
* `days` can be `all`, `weekdays`, `weekends`, or a list such as `Mon;Wed;Fri`.
* Overnight shifts can run past midnight.

## Physician modes

| mode | behaviour | key options |
|---|---|---|
| `constant` | Picks up a new patient every 60/`rate` minutes, as long as someone is waiting | `--rate`, `--mean-dispo-min` |
| `declining` | The rate falls each hour of the shift: linearly, or from an explicit per-hour list | `--rate --decline-per-hour --min-rate`, or `--rate-schedule 3,2.5,2,1.5,1` |
| `dynamic` | Starts with an empty panel and adds patients until it holds `max-active`, then adds one only when a patient is dispositioned | `--max-active`, `--min-gap-min` |

Options shared by all modes:
* `--dispo-dist` sets the pickup-to-disposition time. Choices: `lognormal` (default, uses `--mean-dispo-min` and `--dispo-cv`), `exponential`, `fixed`, `empirical` (draws at random from historical first-clinician-to-disposition times), or `historical` (each patient keeps their own historical time, which isolates the queueing effect).
* `--max-active` also works as a panel cap in `constant` and `declining` modes.
* `--stop-new-last-min 60` means no new patients in the last hour of a shift.

## How simulated LOS is built

```
sim LOS = historical (arrival -> ed_entry)          waiting room, replayed as-is
        + simulated wait in the to-be-seen queue
        + simulated pickup -> disposition time
        + historical (disposition -> departure)     boarding/discharge, replayed as-is
```

Assumptions (all can be changed in the code):
* The queue is first come, first served. Acuity is not modelled.
* When several physicians are free, the one free earliest takes the patient. Ties go to the physician with the fewest active patients.
* At the end of a shift, the physician's active patients are handed off and still reach disposition at their sampled time. The physician takes no new patients.
* The simulation starts with an empty ED, so patients arriving in the first `--warmup-hours` (default 24) are left out of the metrics.
* Patients still in the queue when the simulation ends are reported as `patients_never_seen_in_sim` and are not scored.

## Outputs (in `--out`)

* `summary.json`: MAE, bias and RMSE of LOS, mean and median LOS (historical vs simulated), MAE of door-to-provider time, and data-cleaning counts.
* `patients_sim_vs_hist.csv`: one row per patient with historical and simulated timestamps, LOS, error, and the physician shift that saw them.
* `physician_shifts.csv`: patients seen per physician shift, and patients per hour.
* `hourly_census.csv`: ED census and number waiting to be seen at each hour, historical vs simulated.

## Calibration and model comparison

```bash
python ed_sim.py --history h.csv --shifts s.csv --mode dynamic \
   --sweep max_active=6,8,10,12 --sweep min_gap_min=5,10 --replications 5 --out sweep_dynamic
```

This writes `sweep_results.csv`, sorted by MAE, with the MAE averaged over replications. To compare the three modes fairly, run a sweep for each one and compare their best MAEs. With random disposition times, some MAE is irreducible noise, because every simulated patient gets a new random work-up time. `--dispo-dist historical` takes that noise out.
