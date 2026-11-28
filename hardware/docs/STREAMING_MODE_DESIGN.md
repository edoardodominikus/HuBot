# Streaming motion mode: design for review

Status: design approved 2026-11-24 ("start with the first step"). **Step 1 (simulated tests)
implemented**: `scripts/stream_motion.py`, `traj`/`stream_start` in `arm_server.py`,
`tests/test_stream_motion.py` (25 tests). The `streaming` section in `configs/motion.json` is
present with `approved: false`, so the server refuses both modes on the real arm until the
operator approves the phase 1 values. Each hardware step below still needs its own approval.

Progress: 2026-11-25 phase 1 approved with `max_accel_raw_per_s2` 100. Step 2 PASSED (50 Hz, tick p99 1.9 ms,
`diagnostics/stream-timing-20261125T092154Z.json`). Step 3 PASSED (`scripts/stream_air_test.py`,
`/mnt/hdd/mahjongbot/stream_tests/20261125-173238-air`): 300-count pan move in 4.0 s by `traj` vs about 5.2 s by
`move`, max lag 12 counts, watchdog stop smooth, jitter about 1 count in every mode.
Step 4 PASSED (MahjongBot run `/mnt/hdd/mahjongbot/grasp_runs/20261125-192610-grasp`): tile stood; all four
chains ran as one `traj` each (no fallback, 0 late ticks, work p99 < 3 ms); worst lag 72% of the tracking limit
(wrist_flex, loaded lowering). Last alignment -> torque release 83.4 s vs 108.2 s in the 142.6 s run of 11-23
(carry/tilt/lower/back away 55.9 -> 40.5 s, return home 20.2 -> 14.1 s).
Step 5a (150 counts/s, acceleration 100, servo Goal_Speed ceiling 180; in the air,
`/mnt/hdd/mahjongbot/stream_tests/20261125-200808-air`): NOT reached. Every joint, even the unloaded pan, tops out at
about 115-118 counts/s, so the lag grows through the move (pan 84%, loaded wrist_flex 93% of the stop limit; at
100 counts/s in step 3 it was 12-14%). No stop. Speed returned to 100 / ceiling 150. Open question: is the top speed
set by the Goal_Speed ceiling (about 0.65 x the register) or by the servo's own Acceleration/profile logic?
Answered by a pan-only run with ceiling 250 (`.../20261125-201706-air`, PASS): pan reached 158 counts/s with lag
14-16 counts (14% of the limit). The Goal_Speed ceiling was the cap; the real top speed is roughly 0.65 x the register.
Config back to 100 / 150. BUT the --lift run with the same settings (`.../20261125-202146-air`, PASS, no stop) had
pan topping out at ~122 again (lag 81) and loaded joints at 77-92% of the stop limit: the ceiling explanation is
not confirmed and 150 is not repeatable. Registers read back torque-off afterwards: originals restored (Goal_Speed 0,
Acceleration 0, P 16, D 32, I 0, 12.4 V). Next suspect: the servo's own Acceleration=1 ramp re-planning on each
50 Hz goal write (step 6). Config stays at 100 / 150.
Written 2026-11-23 after the first successful tile stand-ups (best run 142.6 s).

### Changes made while implementing step 1

* **Alarms:** the bus's `sync_read_register_with_error` (already used by `jog_panel.py`) returns
  every motor's status byte in the same single read, so **every motor's alarm bits are checked on
  every tick**, not round robin. Only the temperature is read round robin (one motor every 10th
  tick), and reported in the summary.
* **Start of a trajectory:** the first point must be within 20 counts of the *measured* position
  (not 10 counts of the goal: after settle corrections the goal can sit up to 90 counts away from
  the target). The limiter blends from the current goal into the trajectory within `v_max`/`a_max`.
* **Start and end at rest:** validation assumes the arm is still before the first point and after
  the last, so a trajectory that ends at speed is refused (no overshoot past the end).
* **Unrounded values:** the acceleration check is exact, so clients send float joint values; the
  server rounds when it writes. Rounded integer trajectories are refused with that hint.
* **Contact segment:** must last at least 1.5 s (the lag baseline is taken 1.0 s in, as for
  `move`); the gripper may not change in it. Contact needs `slow_from`.
* **Feed-forward:** for `traj` the limiter is given the trajectory's own speed, so a valid
  trajectory is played exactly (no limiter lag). For `stream` the target speed is taken as zero,
  which makes a moving policy target lag by up to v_max^2 / (2 a_max), about 17 counts at phase 1
  values.
* **Entering the slow segment** while the limiter is behind: the speed cap wins over the
  acceleration cap (a sudden slow-down, never a speed-up).
* **Logs:** every session writes `stream-<label>-<time>.json` (goal, position, reference, gripper
  per tick, plus the summary) to `log_dir`, or `diagnostics/` when none is given.
* **Open question for step 3:** the servos' own `Acceleration` register is 1. If its unit is
  100 counts/s^2 (Feetech STS table, to be confirmed), the servo ramps slower than the proposed
  `max_accel_raw_per_s2` 300 and will lag at the start and end of each motion. Phase 1 could use
  100 to match the servo, then raise it with the register in phase 3.

## 1. Why

The tile stand-up takes about 140 s; the target is about 15 s for "see the tile, go there, pick
it up, flip it". Most of the time is not planning. It is how the server moves the arm:

| Today (`arm_server.py` `move`) | Effect |
|---|---|
| One move = one smoothstep from rest to rest, at most 800 counts | the arm stops between every segment (start-stop motion, visible tremor) |
| 10 Hz control tick (`TICK = 0.1`) | coarse targets; fine for slow moves, too coarse for fast smooth ones |
| Average speed cap 100 counts/s (about 9 deg/s) | long moves take 10-15 s |
| Settle-and-correct phase after a move (up to 5 s) | needed when loaded, wasted otherwise |
| Contact detection from joint lag | only works at slow speed |
| 5 separate position reads and 5 separate writes per tick | about 10 bus transactions per tick; limits the tick rate |

Learned policies (flow matching / diffusion / ACT) and RL also need a different interface: they
send a new target 30-50 times per second and read the joint state back every step. The current
"one command, one move, one reply" protocol cannot carry that.

So the plan is one new motion mode with two front ends that share one safety core:

* **Trajectory mode** (`traj`): the client uploads a whole time-parameterised trajectory; the server
  checks all of it before moving, then plays it at 50 Hz. For the planner (fast stand-up).
* **Stream mode** (`stream`): the client sends one target per step; the server returns the joint
  state each step. For learned policies and teleoperation.

The existing `move`, `gripper`, `freeze`, `release` commands stay unchanged. Nothing about the
current flow changes unless the client asks for the new mode.

## 2. Safety principles (unchanged from today, applied every tick)

1. Only this server talks to the motors. Clients never get raw bus access.
2. Every commanded goal stays inside the reviewed ranges (`validated_ranges_raw`). Out of range =
   stop and hold, as today (`Arm.command`).
3. **The server, not the client, limits speed and acceleration.** Whatever a client sends (a bug,
   a bad policy output, a lost packet), the commanded goal moves at most `v_max * dt` per tick,
   with acceleration at most `a_max`. The worst case is a bounded, smooth motion, never a jump.
4. Tracking check every tick (as `Arm.track`): if a joint is more than its tracking limit behind
   the commanded goal, stop and hold. At speed the normal lag grows, so the limit becomes
   `track_base + track_per_speed * |commanded speed|` (both approved values, see section 6).
5. Any unexpected line, malformed JSON, end of input or a missed deadline = stop and hold.
   SPACE in the MahjongBot window still sends `stop`, as now.
6. Torque caps (`torque_limit_raw` and per-joint overrides) and the gripper cap are unchanged.
7. Motor alarms are still read (see section 5.3; sync reads alone would hide them).
8. If the controlling program disappears: hold 15 s, then release (as today).

## 3. Protocol

### 3.1 Trajectory mode

```json
{"id": 10, "cmd": "traj",
 "dt": 0.02,
 "points": [{"q": {"shoulder_pan": 2099, "...": 0}, "g": 2494}, ...],
 "slow_from": 412,
 "contact": {"joints": ["shoulder_lift", "elbow_flex", "wrist_flex"], "delta": 20},
 "label": "grab-and-flip"}
```

* `points`: joint goals every `dt` seconds (the client does the time parameterisation). `g`
  (gripper goal) is optional per point.
* Before any motion the server validates the whole trajectory and refuses it (`ok: false`,
  nothing moves) if:
  * the first point is more than 10 counts from the current goal;
  * any point is outside the reviewed ranges;
  * any step implies speed above `v_max` or acceleration above `a_max` (per joint);
  * there are more than `max_points` points or the trajectory is longer than `max_duration_s`;
  * `dt` is not one of the allowed rates (0.02 or 0.033 s).
* `slow_from` (optional): from this point index on, the speed limit is the approved descent
  speed and the existing lag-based contact check runs. This is how the near-table end of a grab
  or of the lowering stays slow and contact-checked inside one smooth trajectory.
* During playback, any incoming line stops it (as `move` today).
* One reply at the end: final positions, `reason` (`done`, `stop`, `contact`, `tracking`,
  `range`), and a summary: max lag per joint, tick timing (mean, p99, misses), and the gripper
  result if the gripper moved.

### 3.2 Stream mode

```json
{"id": 20, "cmd": "stream_start", "dt": 0.033, "max_duration_s": 60}
{"q": {...}, "g": 2400}        <- one line per step, no id
{"q": {...}}
{"cmd": "stream_end"}           <- decelerate to a stop and hold
```

* After `stream_start` the server replies once, then emits one state line per tick:
  `{"state": {"t": 1.234, "pos": {...}, "goal": {...}, "g": 2401}}`. This is the policy's
  observation of the arm.
* Each target line replaces the current target; the safety core moves the commanded goal toward
  it within `v_max` and `a_max`.
* **Watchdog:** if no target line arrives for `watchdog_ms` (default 100 ms, about 3 steps), the
  server decelerates to a stop within `a_max`, holds, and ends the stream with reason `watchdog`.
* Any line that is not a target or `stream_end` (including `stop`) = immediate stop and hold.
* Hard limits: `max_duration_s` per stream; the stream ends with reason `timeout` after it.
* `stream` never runs the lag-based contact check (it does not work at speed). Section 7 covers
  table protection for learned policies.

### 3.3 Gripper

Both modes accept a gripper goal per point. The gripper goal is rate-limited by
`grasp.gripper_speed_raw`, uses the approved gripper torque cap, and is clamped to the gripper
range. Stall detection for a grasp stays a separate `gripper` command (the grasp must be a still,
deliberate step).

## 4. Safety core (shared by both modes)

One loop at a fixed rate (50 Hz for `traj`, the stream's `dt` for `stream`):

```
every tick (scheduled on time.monotonic, not sleep-after-work):
    target  = next trajectory point, or latest stream target
    limited = rate_limit(goal_prev, vel_prev, target, v_max, a_max, dt)   # per joint
    check reviewed ranges (limited)           -> stop on violation
    sync_write Goal_Position (5 arm joints [+ gripper])
    pos = sync_read Present_Position
    check tracking: |pos - limited| <= track_base + track_per_speed * |vel|   -> stop
    if slow segment and contact enabled: lag-change contact check (as today)  -> contact
    every 10th tick: read one motor's status/alarm byte (round robin) + its temperature
    log (t, target, limited, pos, tick duration)
    if tick overran by > 1 dt: count a miss; 3 misses in a row -> stop and hold
```

* `rate_limit` is a per-joint second-order limiter: it never exceeds `v_max` or `a_max`, and it
  decelerates in time to stop at the target. So a stopped or lost client never causes a jump.
* **Stop** = set the commanded goal to the current position, then hold (as `Arm.freeze`). A
  controlled deceleration is used only for `stream_end` and the watchdog. A real stop stays
  immediate, as today.

## 5. Implementation notes

### 5.1 Where
* `scripts/stream_motion.py` (new): `RateLimiter`, `SafetyCore`, `TrajectoryPlayer`, `StreamSession`.
* `scripts/arm_server.py`: `traj`, `stream_start`, `stream_end` commands; the line reader gets a
  stream mode where target lines are not stop requests.
* `scripts/move_pose.py`: `Arm.sync_positions()` / `Arm.sync_command()` beside the current
  per-joint versions (the existing `move` keeps using the old ones).
* `configs/motion.json`: new `streaming` section (section 6), `approved: false` until reviewed.

### 5.2 Bus timing
Today each tick does 5 `read_status` calls and 5 single writes. LeRobot's bus provides
`sync_read("Present_Position")` and `sync_write("Goal_Position", {...})`: one transaction each.
A 50 Hz loop needs the tick (write + read + checks + log) well under 20 ms. Step 2 of the test
plan measures this with torque off before anything moves.

### 5.3 Alarms with sync reads
`read_status` keeps each motor's status byte (overload, overheat, voltage); a plain `sync_read`
drops it. The core reads one motor's status byte every 10th tick (each motor every 0.5 s at
50 Hz), plus temperatures, and stops on any alarm, the same as today.

### 5.4 Servo registers
* `Goal_Speed` (servo-internal speed limit) stays at the approved `servo_speed_raw`, set at least
  1.2 x `v_max` so the servo does not lag the stream by design.
* `Acceleration` register: stays at today's value (1) in phase 1. Setting it to 0 (no
  servo-side ramp, the server's limiter does the ramp) is a separate approval in phase 3, after
  measurements.
* `P_Coefficient` (currently 16): tuning for the tremor is a separate, measured step (phase 3).

### 5.5 Logging and datasets
Every `traj` or `stream` session writes a per-tick log (target, limited goal, position, tick
time) to the run folder the client gives (`log_dir`, e.g. on `/mnt/hdd/mahjongbot/`). This is the
data for system identification (making the simulation match) and for LeRobot datasets.

## 6. New `motion.json` section (proposed values for phase 1)

Phase 1 keeps today's approved speed: it only removes the stop-start, so it changes smoothness,
not peak speed.

```json
"streaming": {
  "approved": false,
  "rates_hz": [30, 50],
  "max_speed_raw_per_s": 100,
  "max_accel_raw_per_s2": 300,
  "track_base_raw": 60,
  "track_per_speed_s": 0.4,
  "track_limit_overrides_raw": {"shoulder_lift": 100, "elbow_flex": 110},
  "watchdog_ms": 100,
  "max_points": 3000,
  "max_duration_s": 60,
  "tick_miss_stop": 3
}
```

Later phases raise `max_speed_raw_per_s` and `max_accel_raw_per_s2` in steps, each one approved
after the previous step's measurements (section 8).

## 7. Client side (MahjongBot)

* **Trajectory generation:** the planner already produces collision-checked waypoints (hover,
  lean-back, grab, lift, tilt, lowering, back-away). New: blend them into one smooth path and
  time it as fast as `v_max` and `a_max` allow (time-optimal path parameterisation, e.g. TOPP-RA,
  or synchronised trapezoids with blends). Then check the whole timed path against the table
  model at 50 Hz samples before sending (the same checks as today, at higher resolution).
* **Near-table ends:** the last 20 mm of the grab and of the lowering use `slow_from`, so they stay
  slow and contact-checked inside the same trajectory.
* **Learned policies (later):** the policy runner (LeRobot) sends `stream` targets. Before
  sending, each target passes the MahjongBot model's table check (housing and held tile above
  the table, the same as `check_leg`). A target that fails = `stream_end` and hold. Optional
  later: a small forward-kinematics floor check inside the server itself, so table protection
  does not depend on the client.

## 8. Test plan (each hardware step needs its own approval)

| Step | What | Motion | Pass criteria |
|---|---|---|---|
| 1 | Unit tests on `SimBus` (existing fakes): limiter bounds, trajectory validation, watchdog, stop on any line, range/tracking stops, alarm polling, tick-miss stop | none | all pass; existing 52 server tests unchanged |
| 2 | Bus timing, **torque off**: 30 s of sync reads + no-op writes at 50 Hz | none | p99 tick < 12 ms, no read errors |
| 3 | In the air, today's speed (100 counts/s): a 300-count `traj` move, then the same with `stream` replaying it | small, high above the table | max lag within limits; smoother than `move` (logged tremor amplitude lower); watchdog test (client pauses) stops cleanly |
| 4 | Full stand-up via `traj` at today's speed | normal task | tile stands; time vs 142.6 s (simulation 2026-11-25: motion ~121 s -> ~103 s; the earlier 60-80 s estimate was too optimistic: slow contact moves, gripper and camera steps are unchanged) |
| 5 | Speed steps 150 -> 200 -> 300 counts/s (and acceleration), each in the air first, then the task | stepwise | lag, overshoot, temperature, success rate recorded; next step approved from the data |
| 6 | Servo tuning (Acceleration register, P_Coefficient) for the tremor | in the air | measured tremor reduction, no oscillation |

Metrics logged on every hardware step: per-joint max lag, overshoot at stops, position spread
while holding (tremor), tick timing (mean, p99, misses), motor temperatures, task time, and
whether the tile stood.

## 9. Risks and open questions

* **Python timing jitter:** a 50 Hz loop in Python is normally fine, but GC pauses or a busy
  machine can miss ticks. Mitigation: monotonic scheduling, the tick-miss stop, and running the
  server at a higher priority if step 2 shows jitter.
* **Bus bandwidth:** if sync read + write cannot hold 50 Hz reliably, use 30 Hz (allowed in
  the config).
* **Servo-side behaviour:** how the STS3215 `Goal_Speed`/`Acceleration` registers interact with a
  fast-changing goal is measured in steps 3 and 5, not assumed.
* **Power supply:** at higher speeds and loads, check the supply voltage under load (servo
  `Present_Voltage`) so the motors are not starved.
* **Emergency stop:** above about 200 counts/s a software stop may not be fast enough. A hardware
  switch that cuts motor power should be in reach before step 5.
* **Contact at speed:** lag-based contact detection stays limited to slow segments.
  Load-based detection (`Present_Load`) could replace it later; not in this design.

## 10. Decisions needed from the operator

1. Approve this design (or ask for changes) before implementation starts.
2. Approve the phase 1 `streaming` values in section 6 (same peak speed as today).
3. Approve test step 2 (bus timing, torque off) when the code is ready.
4. Arrange a hardware emergency stop (motor power switch) before the speed steps in step 5.
