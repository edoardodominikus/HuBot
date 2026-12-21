import io
import json
from types import SimpleNamespace

import pytest
from test_execution_supervisor import plan, rig, start  # noqa: F401  (pytest fixture)

from scripts.joint_feedback import check_positions
from scripts.play_table import CameraDebugHandler


def http(s, data=None, origin="http://127.0.0.1:5011"):
    output = io.BytesIO()
    body = json.dumps(data).encode() if data else b""
    method = "POST" if data else "GET"
    headers = f"{method} /debug/token/execution HTTP/1.0\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    sock = SimpleNamespace(
        makefile=lambda *args: io.BytesIO(headers.encode() + body), sendall=output.write
    )
    server = SimpleNamespace(room="/debug/token/", server_port=5011, supervisor=s)
    CameraDebugHandler(sock, ("127.0.0.1", 1234), server)
    header, body = output.getvalue().split(b"\r\n\r\n", 1)
    code = int(header.split()[1])
    return code, json.loads(body) if code == 200 else None


def test_web(rig):
    start(rig, plan())
    assert http(rig, {"action": "stop"}, "http://other")[0] == 403
    assert http(rig, {"action": "authorize"})[0] == 409
    for step in ("approach", "grab", "place"):
        status = http(rig)[1]
        assert status["allowed"] == [step]
        req = dict(action=step, plan_id=status["plan_id"])
        assert http(rig, req)[0] == 200
        rig.worker.join(0.5)
        assert http(rig, req)[0] == 409
    assert http(rig)[1]["state"] == "complete"


def test_interrupt(rig):
    token = start(rig, plan())["plan_id"]
    client = rig.controller.clients["right"]
    client.hold.clear()
    assert http(rig, dict(action="approach", plan_id=token))[0] == 200
    assert http(rig, dict(action="stop"))[1]["state"] == "stopped"
    assert client.stopped.wait(0.3)
    client.hold.set()
    rig.worker.join(0.5)
    assert not http(rig)[1]["allowed"]


def test_joints():
    limits = {str(i): [971, 2296] for i in range(6)}
    assert check_positions(dict.fromkeys(limits, 923), limits)
    assert not check_positions(dict.fromkeys(limits, 1100), limits)
    with pytest.raises(ValueError):
        check_positions({}, limits)


def test_live_limit_boundary_cannot_be_park(rig):
    p=plan()
    p["park"]["left"]["elbow_flex"]=3000
    with pytest.raises(ValueError,match="planning margin"):
        start(rig,p)
    assert not rig.controller.clients["right"].messages
