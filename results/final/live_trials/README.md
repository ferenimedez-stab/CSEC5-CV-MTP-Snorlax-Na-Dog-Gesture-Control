# Live robot trials (Final requirement: at least 50 real-world samples)

Fill in `trials.csv` while the robot runs on its own camera. It already lists 50 trials, 10 per gesture.

## How to run a session

```bash
python src/control/gesture_drive.py --source esp32 --port COM3      # Windows; on a Mac use /dev/cu.usbserial-...
```

- The program logs every decision to `results/final/logs/gesture_drive_<date>_<time>.csv`: frame time, command time, latency, inference time, state, label, confidence, number of hands, operator lock, STOP-wins, command, reason, emergency stop.
- Keys: SPACE emergency stop on/off, `u` release the operator lock, `m` mirror, `q` or ESC quit (the robot stops).
- No manual commands, prerecorded video or hand-picked images during a trial: the robot must act on the live camera only.

## What to record per trial

| Column | What to write |
|---|---|
| `date` | YYYY-MM-DD |
| `operator` | member id (p01, p02, ...) or `guest` for a non-member |
| `room`, `lighting`, `distance_m` | where, how bright (e.g. normal / dim / backlit), about how far from the camera |
| `gesture_shown` | already filled in |
| `intended_command` | already filled in (S, F, B, L, R) |
| `executed_command` | what the robot actually did |
| `correct` | Y if executed = intended |
| `log_file` | the `gesture_drive_*.csv` of that session |
| `notes` | anything unusual (second person in view, robot hit something, e-stop used) |

Use several people, including non-members, and more than one room or lighting condition.
Accuracy = share of trials marked Y; also report it per gesture.
Latency comes from the `latency_ms` column of the log files.
