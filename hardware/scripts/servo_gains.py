"""Session position-loop gains for arm_server.py (configs/motion.json `servo_gains`).

The STS3215 position loop runs inside each servo with P_Coefficient (default here 16), I and D. A soft P
lets joints that move slowly in a coordinated motion stick, then jump: their goal changes by 1 count every
few 50 Hz ticks and the servo ignores errors inside its 1-count dead zone (MahjongBot logs, 2026-11-30).

Only P is changed, only while arm_server runs, and only when `servo_gains.approved` is true:
  1. before torque comes on: every listed motor must be torque-off; read its P, write the new value, read back
  2. on exit (after torque is released): write the original P back and read it back
A failed write or read-back restores what was already changed and refuses to start. A crashed process can
leave the session value in a servo; motion_preflight.py (read only) shows the current P of every motor.
"""

P_MIN, P_MAX = 8, 32          # hard bounds for a session value, whatever the config says


def check_gains(profile, motors):
    """The approved {motor: P} map, or None when the section is missing or not approved. Raises on bad values."""
    sec = profile.get("servo_gains")
    if not sec or sec.get("approved") is not True:
        return None
    p = sec.get("p_coefficient_raw")
    if not isinstance(p, dict) or not p:
        raise ValueError("servo_gains.p_coefficient_raw must map motor names to P values")
    for name, value in p.items():
        if name not in motors:
            raise ValueError(f"servo_gains: unknown motor {name!r}")
        if not isinstance(value, int) or not P_MIN <= value <= P_MAX:
            raise ValueError(f"servo_gains: {name} P {value!r} outside {P_MIN}-{P_MAX}")
    return dict(p)


def apply_gains(bus, gains, read, write):
    """Write the session P values (torque must be off). Returns the original values to restore."""
    for name in gains:
        if read(bus, name, "Torque_Enable"):
            raise RuntimeError(f"servo_gains: {name} torque is on; P is only changed with torque off")
    originals = {name: int(read(bus, name, "P_Coefficient")) for name in gains}
    done = {}
    try:
        for name, value in gains.items():
            write(bus, name, "P_Coefficient", value)
            done[name] = originals[name]
            back = int(read(bus, name, "P_Coefficient"))
            if back != value:
                raise RuntimeError(f"servo_gains: {name} P reads {back} after writing {value}")
    except Exception:
        restore_gains(bus, done, read, write)
        raise
    return originals


def restore_gains(bus, originals, read, write):
    """Write the original P values back. Returns a list of problems (empty when every motor reads back right)."""
    problems = []
    for name, value in originals.items():
        try:
            write(bus, name, "P_Coefficient", value)
            back = int(read(bus, name, "P_Coefficient"))
            if back != value:
                problems.append(f"{name} P reads {back}, expected {value}")
        except Exception as exc:  # keep going: restore every other motor
            problems.append(f"{name}: {exc}")
    return problems
