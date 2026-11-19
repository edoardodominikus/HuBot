# SO-101 (left) powered joint test plan

Prepared 2026-11-19. Nothing in this plan has been run. Every powered stage
needs your own approval: you edit `configs/motion.json`, and you type
`ARM <joint>` at the prompt. The operator stays at the 12 V switch the whole time.

All commands run from `so101_workspace/`.

## Why the 2026-11-13 shoulder-pan nudge failed (best reading of the log)

The target was 12 counts away. The joint moved 2047 → 2049 → 2054 → 2055 in
3 s, then crept on to 2057 (2 counts short) after the timeout.

- The commanded speed (50 counts/s) should have covered 12 counts in about
  0.25 s, so speed wasn't the limit.
- The slow creep at the end looks like the servo's position loop running out
  of push near the target. With a 30% torque cap (300/1000), the restoring
  force drops as the error gets smaller, and gear friction stops it a few
  counts early.
- The timeout was 3 s then. It's 5 s now, and the tolerance is 3 counts, so
  the same run would probably pass today. It still showed the loop is weak at
  this torque cap.
- We have never read the servo's P/I/D gains. LeRobot writes P=16, I=0, D=32
  every time it connects. The factory default is higher. If the gains are
  still the factory values, behaviour will differ once LeRobot drives the arm.

Separately, shoulder lift and elbow readings changed between checks. That was
almost certainly the limp arm sagging or being moved while unpowered. The
stages below avoid it by resting or holding each link.

## Pass and stop rules (every stage)

**Pass:**
- The joint reaches within 3 counts of the target within 5 s, and back again.
- Torque reads off afterwards.
- Every other joint is within 5 counts of where it started (check with
  `joint_stream.py` before and after).
- Status is 0 (no faults), temperature is under 50 °C, voltage is 11.5–12.6 V.

**Stop immediately and cut 12 V if:**
- there's a buzzing or grinding noise
- anything moves that you didn't command
- the script prints a tracking error, timeout or communication error
- a link is about to hit something

Don't retry a failed stage. Write down what happened (copy the terminal output)
and send it to me first.

## Stage 0: hands-on check (no power to motors)

1. The base clamp is tight. Nothing wobbles when you push the shoulder sideways.
2. The cables have slack through the whole wrist-roll and pan range.
3. The 12 V supply is the 8 A adapter, and its plug or switch is within reach.
4. The second arm stays disconnected.
5. Clear the table except the mahjong tile and marker. Nothing sits under the
   arm.

## Stage 1: read-only preflight and gain readout

```bash
./scripts/run.sh python scripts/motion_preflight.py
```

This must print PASS: all six torque off, status 0, voltage around 12.4 V.

I'll add a read-only readout of `P/I/D_Coefficient`, `Min/Max_Angle_Limit`,
the dead zones and `Protection_Current` to this script before we start. It
only reads registers, so it doesn't change the safety picture.

## Stage 2: shoulder pan retest (already approved in motion.json)

**Pose:** the arm folded in its rest pose, forearm resting on its support, so
nothing hangs.

```bash
./scripts/run.sh python scripts/joint_stream.py      # note the six readings, Ctrl+C
./scripts/run.sh python scripts/manual_joint_control.py --joint shoulder_pan --allow-motion
# type: ARM shoulder_pan, then +  (wait for settle), then r
./scripts/run.sh python scripts/joint_stream.py      # compare with the readings before
```

- **Expected:** a barely visible 1° turn, then a return.
- **If it stalls 4–6 counts short again:** the loop is too weak at a 30%
  cap. Next step is a 40% cap (`torque_limit_raw: 400`), not a longer timeout.
  Only you can approve that change.

When it passes, record it in `diagnostics/STATUS.md`. Each later stage then
adds its joint to `validated_ranges_raw` in `configs/motion.json`, and you
update `reviewed_by` with the date and what you checked.

## Stage 3: wrist roll (no gravity load)

**Before powering:**
- Run `joint_stream.py` and turn the roll by hand both ways until the camera
  cable gets tight. Note both raw readings.
- The cable-safe range is those readings minus about 100 counts each side.
  That range goes into `validated_ranges_raw.wrist_roll`. The script refuses
  this joint until the range is there.

```bash
./scripts/run.sh python scripts/manual_joint_control.py --joint wrist_roll --allow-motion
```

## Stage 4: wrist flex (small gravity load)

**Pose:** the arm in rest pose, with the gripper resting on the table or held
lightly by hand.

**Range:** `validated_ranges_raw.wrist_flex: [1533, 3180]`. That's the
calibration range; the script only allows ±12 counts from the start anyway.

Same command with `--joint wrist_flex`.

## Stage 5: elbow flex (gravity load)

**Pose:** hold the forearm lightly from below. When torque comes on, the
joint has to hold the forearm against gravity at a 30% cap. Don't let go.
Your hand is there to catch a sag, not to resist the motion.

**Range:** `[651, 2841]`. Nudge away from the nearer end stop. The script
rejects any target outside the range.

## Stage 6: shoulder lift (largest gravity load)

**Pose:** the arm in rest pose. Support the upper arm and forearm with one hand.

**Range:** `[1015, 3248]`.

**Caution:** the rest pose sits near 1027, only 12 counts above the stop, so
only the step away from the stop is allowed. Check which sign (+ or −) that is
from the reading first.

- **If the joint can't hold position at 30%** (tracking error as soon as torque
  comes on), stop. Raising the cap for this joint is a separate decision.

## Stage 7: gripper

**Prerequisites:**
- Stages 2–6 have passed, and `joint_tests_passed: true` is set by you.
- `gripper_open_direction` is set. Readings so far suggest opening increases
  the count (calibration range 2047–3048, closed ≈ 2050–2350), so +1. Confirm
  it by opening the jaws by hand with `joint_stream.py` running.
- Nothing is in the jaws.

```bash
./scripts/gripper_test.sh --allow-motion
# type: ARM gripper, then o, then r
```

## Stage 8: larger single-joint steps

The current controller allows exactly one 12-count nudge and a return. To move
usefully, each joint then needs steps of about 100 counts (≈ 9°), still one
joint at a time, with the same pass rules.

This needs a small change to the controller to allow a larger approved step.
I'll write it after Stage 7 passes, and you review the profile values before
use.

## Stage 9: whole-arm hold, then slow multi-joint moves

1. **Hold test:** all six joints torque on at the current pose with a low
   cap, no motion, for 10 s. Then torque off with the arm supported. This
   confirms the arm can hold itself.
2. **Slow moves:** small interpolated moves of all joints together (under
   2°/s), from rest to a "hover" pose 8 cm above the empty table.
3. **Powered calibration:** with the arm holding its own pose, rerun the
   wrist-camera calibration with the arm stepping through about 50 poses by
   itself. Expected result: a few mm instead of 1–2 cm.
4. **Tile approach:** hover above the tile, centre it in the wrist camera,
   descend, close the gripper, lift 2 cm.

Each of these gets its own script and its own approval, written once the
stage before has passed.
