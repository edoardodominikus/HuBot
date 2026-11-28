"""Shared paths and a bus opener that does not configure or enable any motor."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("left", "right")


def arm_side():
    """Which arm this process drives: --arm (via select_arm) or SO101_ARM; default left (the original setup)."""
    side = os.environ.get("SO101_ARM", "left")
    if side not in ARMS:
        raise ValueError(f"SO101_ARM must be one of {ARMS}, not {side!r}")
    return side


def select_arm(side):
    """Set the arm for this process and the programs it starts (e.g. arm_server.py)."""
    if side is not None:
        if side not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        os.environ["SO101_ARM"] = side
    return arm_side()


def add_arm_argument(parser):
    parser.add_argument("--arm", choices=ARMS, default=None,
                        help="which arm (default: SO101_ARM or left); the right arm uses configs/right/")


def config_path(name, side=None):
    """configs/<name> for the left arm (unchanged layout), configs/right/<name> for the right arm."""
    side = side or arm_side()
    return ROOT / "configs" / name if side == "left" else ROOT / "configs" / side / name


def calibration_path(side=None):
    return ROOT / "configs/calibration" / f"so101_{side or arm_side()}.json"


def load_profile():
    """motion.json of the selected arm; its calibration_file must be that arm's calibration."""
    profile = json.loads(config_path("motion.json").read_text())
    if (ROOT / profile["calibration_file"]).resolve() != calibration_path().resolve():
        raise ValueError(f"{config_path('motion.json')} names {profile['calibration_file']}, "
                         f"not the {arm_side()} arm's {calibration_path().relative_to(ROOT)}")
    return profile

def fault_names(status):
    # FEETECH STS memory table, section 3.2 Servo Status.
    bits = {1: "voltage", 2: "magnetic encoder", 4: "temperature", 8: "current", 32: "load"}
    labels = [name for mask, name in bits.items() if status & mask]
    if status & ~sum(bits):
        labels.append(f"reserved or unknown bits 0x{status & ~sum(bits):02x}")
    return labels

def write_reg(bus, name, register, value):
    """bus.write, with the motor and register named in any error."""
    try:
        bus.write(register, name, int(value), normalize=False)
    except Exception as exc:
        raise RuntimeError(f"{name}: writing {register}={int(value)} failed: {exc}") from exc


def hardware():
    side = arm_side()
    path = config_path("hardware.json")
    if not path.exists():
        raise FileNotFoundError(f"No hardware config for the {side} arm ({path.relative_to(ROOT)}). "
                                "Run the read-only inventory first.")
    cfg = json.loads(path.read_text())
    if cfg.get("robot_id") != f"so101_{side}":
        raise RuntimeError(f"{path.relative_to(ROOT)} is for {cfg.get('robot_id')!r}, not so101_{side}. Not continuing.")
    other = config_path("hardware.json", "right" if side == "left" else "left")
    if other.exists() and json.loads(other.read_text()).get("port") == cfg.get("port"):
        raise RuntimeError("The left and right arm configs name the same serial port. Not continuing.")
    return cfg

def open_bus(port=None, identify_only=False):
    cfg = hardware()
    if not identify_only and not cfg["hardware_confirmed"]:
        raise RuntimeError("Hardware inventory not confirmed. Complete the read-only inventory first.")
    port = port or cfg["port"]
    if not os.access(port, os.R_OK | os.W_OK):
        raise PermissionError(f"No read/write access to {port}. Check device ACL and host device visibility.")
    users = subprocess.run(["fuser", str(Path(port).resolve())], capture_output=True, text=True)
    if users.returncode == 0 and users.stdout.strip():
        raise RuntimeError(f"Serial port already held by process(es) {users.stdout.strip()}. Stop and inspect the owner.")
    if users.returncode not in (0, 1) or "Cannot" in users.stderr:
        raise RuntimeError("Cannot inspect serial port users. Check from the host before opening it.")
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
    bus = SerialMotorsBus(port=port, motors={
        name: Motor(mid, cfg["expected_model"], MotorNormMode.RANGE_M100_100)
        for name, mid in cfg["motors"].items()
    })
    bus.default_baudrate = cfg["baudrate"]
    # Opening and the default handshake only read. Never call Robot.connect():
    # that also calls configure() and writes motor registers.
    bus.connect(handshake=not identify_only)
    return bus

READ_ATTEMPTS = 3   # a lone late reply (50 ms timeout) stopped two runs at torque-on on 2026-11-25; reads are safe to repeat


def read_status(bus, name, register, attempts=READ_ATTEMPTS):
    """Preserve all alarm bits instead of hiding them in a successful value read. A read that times out is
    tried again (up to `attempts` in all); each retry is reported on stderr. The 50 Hz streaming loop does
    its own sync read without retries (a missed tick there is a stop by design)."""
    mid = bus.motors[name].id
    for k in range(attempts):
        try:
            value, status = bus._connected_bus.read_register_with_error(mid, register.lower(), retries=0)
            break
        except Exception as exc:  # name the motor and register (a bare "Operation timed out" says neither)
            if k + 1 >= attempts:
                raise RuntimeError(f"{name} (id {mid}): reading {register} failed {attempts} times: {exc}") from exc
            print(f"bus: {name} (id {mid}) {register} read failed ({exc}); retrying", file=sys.stderr, flush=True)
    if status:
        raise RuntimeError(f"{name}: {register} reported status 0x{status:02x} ({', '.join(fault_names(status))}). Stop and inspect motor alarms.")
    return int(value)
