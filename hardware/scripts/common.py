"""Shared paths and a bus opener that does not configure or enable any motor."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARDWARE = ROOT / "configs/hardware.json"

def fault_names(status):
    # FEETECH STS memory table, section 3.2 Servo Status.
    bits = {1: "voltage", 2: "magnetic encoder", 4: "temperature", 8: "current", 32: "load"}
    labels = [name for mask, name in bits.items() if status & mask]
    if status & ~sum(bits):
        labels.append(f"reserved or unknown bits 0x{status & ~sum(bits):02x}")
    return labels

def hardware():
    return json.loads(HARDWARE.read_text())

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

def read_status(bus, name, register):
    """Preserve all alarm bits instead of hiding them in a successful value read."""
    mid = bus.motors[name].id
    value, status = bus._connected_bus.read_register_with_error(mid, register.lower(), retries=0)
    if status:
        raise RuntimeError(f"{name}: {register} reported status 0x{status:02x} ({', '.join(fault_names(status))}). Stop and inspect motor alarms.")
    return int(value)
