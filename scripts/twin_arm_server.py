"""Optional WebMotion entry point for the installed SO101 server.

Runs under the controller's normal run.sh environment. The original main, command
loop, STOP detection, calibration, limits and torque lifecycle stay in charge.
No telemetry requests travel through the command channel.
"""

import json
import os
import sys
import time
from pathlib import Path


class EncoderTap:
    """One way nonblocking telemetry. Slow or closed readers cannot delay a move."""

    def __init__(self, fd, side):
        self.fd = fd
        self.side = side
        os.set_blocking(fd, False)
        os.set_inheritable(fd, False)

    def send(self, positions, goal=None, error=None):
        if self.fd is None:
            return
        try:
            data = (
                json.dumps(
                    dict(
                        side=self.side,
                        stamp_ns=time.monotonic_ns(),
                        positions=positions,
                        goal=goal,
                        error=error,
                    ),
                    allow_nan=False,
                ).encode()
                + b"\n"
            )
            if len(data) <= 4096:
                os.write(self.fd, data)
        except BlockingIOError:
            pass
        except (OSError, TypeError, ValueError):
            self.fd = None


def instrument(server, tap):
    """Observe existing reads on the server thread, including trajectory ticks."""
    original_serve = server.serve
    original_handle = server.handle
    in_command = False

    def handle(*args, **kwargs):
        nonlocal in_command
        in_command = True
        try:
            return original_handle(*args, **kwargs)
        finally:
            in_command = False

    server.handle = handle

    def serve(arm, grip, g, stream=None, log=None, motion=None):
        if stream is not None:
            raise ValueError("Expected the installed server's stdin")
        arm_read, jaw_read = arm.positions, grip.position

        def positions():
            pos = arm_read()
            tap.send(pos, arm.goal)
            return pos

        def jaw():
            value = jaw_read()
            tap.send({"gripper": value})
            return value

        arm.positions, grip.position = positions, jaw
        if motion is not None:
            trajectory_read = motion.io.read

            def trajectory():
                pos = trajectory_read()
                tap.send(pos, arm.goal)
                return pos

            motion.io.read = trajectory

        class Reader(server.LineReader):
            # The installed serve loop blocks in readline only between commands.
            # During moves, STOP and stream consumers call ready(0) first. They
            # must receive the buffered line immediately, without a motor read.
            def readline(self):
                while not in_command and tap.fd is not None and not self.ready(0.05):
                    try:
                        pos = {}
                        for name in (*server.ARM, "gripper"):
                            if self.ready(0):
                                return super().readline()
                            pos[name] = server.read_status(
                                arm.bus, name, "Present_Position", attempts=1
                            )
                    except Exception as exc:
                        tap.send({}, error=f"Idle feedback stopped: {exc}")
                        tap.fd = None
                        break
                    tap.send(pos)
                return super().readline()

        return original_serve(
            arm, grip, g, stream=Reader(sys.stdin.fileno()), log=log, motion=motion
        )

    server.serve = serve


if __name__ == "__main__":
    # Match the import root of "python scripts/arm_server.py" from run.sh.
    sys.path[0] = str(Path(os.environ["SO101_ROOT"]) / "scripts")
    import arm_server

    instrument(
        arm_server,
        EncoderTap(int(os.environ.pop("HUBOT_ENCODER_FD")), os.environ["SO101_ARM"]),
    )
    arm_server.main()
