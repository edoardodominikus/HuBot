"""Exercise the physical review path without camera devices or detector jobs."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.commission_table import ROOT
from scripts.physical_session import Session, read_json
from scripts.player_debug import status
from scripts.session_scan import save_result
from scripts.table_advisor import Advisor, marks_for

HAND = "1m 1m 3m 4m 5m 6s 7s 8s 1p 2p 3p 7p 8p 1z 1z 2z".split()
POSE = (
    ROOT
    / json.loads((ROOT / "configs/stand_setup.json").read_text())["table_calibration"]
)


class TestTable:
    @pytest.fixture(autouse=True)
    def rig(self, tmp_path):
        self.path = tmp_path / "demo"
        self.session = Session(self.path, POSE, device_map={})
        self.advisor = Advisor(self.path, False)
        self.count = 0
        self.t = time.monotonic() - 0.25
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.depth = np.ones((480, 848), np.uint16)
        self.discards = {}
        self.hand = HAND.copy()
        self.seq = 0

    def frame(self, n=1):
        for _ in range(n):
            self.t = max(self.t + 0.001, time.monotonic() - 0.05)
            self.count += 1
            self.image[0, 0, 0] = self.count
            feeds = {
                k: SimpleNamespace(
                    error=None,
                    get=lambda k=k: (
                        self.depth if k == "depth" else self.image,
                        self.t,
                    ),
                )
                for k in ("rgb", "depth", "left", "right")
            }
            self.session.collect(feeds)
            meta = read_json(self.path / "latest.json")
            survey = self.session.survey

            def box(p, tile):
                x, y = p
                return dict(
                    box=[x - 5, y - 5, x + 5, y + 5], tile=tile, confidence=0.92
                )

            boxes = [box(p, t) for p, t in zip(survey.rack(), self.hand)]
            for name, x, y in marks_for(self.advisor.layout):
                if name in self.discards:
                    boxes.append(
                        box(survey.project([[x, y, 14]])[0], self.discards[name])
                    )
            save_result(
                self.path, meta, self.image, boxes, 32, getattr(self, "weights", "test")
            )
            self.key = meta["bundle"]
        return self.advisor.inspect(self.key)

    def confirm(self, action, dealer=1, drawable=64, **kwargs):
        req = dict(
            action=action,
            sequence=self.seq,
            reviewed=True,
            drawable=drawable,
            dealer=dealer,
            **kwargs,
        )
        self.advisor.inspect(self.key, req)
        self.seq += 1
        return req

    def start(self):
        with pytest.raises(ValueError, match="three"):
            self.frame()
        self.frame(2)
        self.confirm("Start hand")
        self.frame()
        self.confirm("Confirm draw")

    def test_slide_layout(self):
        self.advisor = Advisor(self.path, False, layout="slide")
        self.frame(3)
        self.confirm("Start hand", dealer=0)
        self.discards["FL1"] = "4f"
        assert self.frame(3)["pending_flower"]
        self.confirm("Confirm flower")
        assert self.frame()["replacement_hint"] == "W40 upper"
        with pytest.raises(ValueError, match="layout"):
            Advisor(self.path, False).inspect(self.key)

    def test_consecutive_flowers(self):
        self.discards["FL1"] = "1f"
        assert self.frame(3)["flowers"] == ["1f"]
        self.confirm("Start hand", dealer=0, drawable=63)
        self.hand.append("6f")
        with pytest.raises(ValueError, match="Expose"):
            self.frame(3)
        self.hand.pop()
        for slot, face in [("FL2", "6f"), ("FL3", "8f")]:
            self.discards[slot] = face
            with pytest.raises(
                ValueError, match="Flower row changed|Expose the flower"
            ):
                self.frame()
            view = self.frame(2)
            assert view["actions"] == ["Confirm flower"] and not view["decision"]
            self.confirm("Confirm flower")
            waiting = self.frame()
            assert waiting["phase"] == "awaiting_replacement_draw"
            assert waiting["replacement_hint"] == (
                "W40 lower" if slot == "FL2" else "W39 upper"
            )
        self.hand.append("4s")
        assert self.frame(3)["actions"] == ["Confirm draw"]
        self.confirm("Confirm draw")
        turn = read_json(self.path / "turn.json")
        assert turn["state"]["robot_flowers"] == ["1f", "6f", "8f"]
        assert turn["records"][-1]["drawable"] == 60
        assert turn["state"]["phase"] == "awaiting_discard"
        assert turn["state"]["decision"]
        self.discards.pop("FL3")
        with pytest.raises(ValueError, match="previous flowers"):
            self.frame(3)

    def test_flower_reject_duplicate_and_gap(self):
        self.discards = {"FL2": "1f"}
        with pytest.raises(ValueError, match="distinct"):
            self.frame(3)
        self.discards["FL1"] = "1f"
        with pytest.raises(ValueError, match="distinct"):
            self.frame(3)

    def test_last_flower_blocks_replacement(self):
        self.frame(3)
        self.confirm("Start hand", dealer=0, drawable=1)
        self.discards["FL1"] = "7f"
        with pytest.raises(ValueError, match="Last drawable"):
            self.frame(3)

    def test_claim(self):
        self.start()
        self.discards["DR01"] = "1z"
        with pytest.raises(ValueError, match="changed"):
            self.frame()
        result = self.frame(2)
        assert result["decision"]["action"] == "PON" and result["target"] is None
        req = self.confirm("Confirm discard")
        with pytest.raises(ValueError):
            self.advisor.inspect(self.key, req)
        result = self.frame()
        assert result["target"]["slot"] == "DR01" and result["target"]["arm"] == "Right"
        server = SimpleNamespace(
            debug_path=self.path, recording=None, advisor=Advisor(self.path, False)
        )
        response = status(server)
        json.dumps(response)
        assert (
            response["advice"]["target"]["id"] == "table-3"
            and not response["motion_allowed"]
        )
        self.discards.clear()
        assert self.frame(3)["review_claim"]
        with pytest.raises(ValueError):
            self.confirm("Verify HuBot meld")
        self.hand.remove("1z")
        self.hand.remove("1z")
        assert "Verify HuBot meld" in self.frame(3)["actions"]
        self.confirm(
            "Verify HuBot meld",
            discard="table-3",
            responses={"0": "PON", "2": "PASS", "3": "PASS"},
        )
        result = self.frame()
        assert result["target"]["slot"].startswith("H") and result["history"] == []
        assert result["target"]["tile"] == result["decision"]["tile"]

    def test_duplicate_and_prior(self):
        self.start()
        self.discards["DR01"] = "2z"
        self.frame(3)
        self.confirm("Confirm discard")
        assert self.frame()["target"] is None
        self.confirm(
            "All players passed",
            discard="table-3",
            responses={"0": "PASS", "2": "PASS", "3": "PASS"},
        )
        self.frame()
        self.confirm("Confirm draw")
        self.discards["DF01"] = "2z"
        view = self.frame(3)
        assert view["latest"]["slot"] == "DF01" and view["history"][0]["slot"] == "DR01"
        self.confirm("Confirm discard")
        del self.discards["DR01"]
        with pytest.raises(ValueError):
            self.frame(3)

    def test_tamper_and_stale(self, monkeypatch):
        self.frame(3)
        with monkeypatch.context() as clock:
            clock.setattr(time, "monotonic_ns", lambda: int(self.key) + 2_000_000_001)
            with pytest.raises(ValueError, match="expired"):
                Advisor(self.path, True).inspect(self.key)
        (self.path / "frames" / self.key / "rgb.png").write_bytes(b"invalid")
        with pytest.raises(ValueError, match="changed"):
            self.advisor.inspect(self.key)

    def test_opponent_hu_priority(self):
        self.start()
        self.discards["DR01"] = "1z"
        self.frame(3)
        self.confirm("Confirm discard")
        view = self.frame()
        assert view["claim_window"]["options"]["0"] == ["PASS", "PON"]
        with pytest.raises(ValueError, match="discard"):
            self.confirm("All players passed")
        choices = {"0": "PON", "2": "HU", "3": "HU"}
        with pytest.raises(ValueError, match="priority"):
            self.confirm("All players passed", discard="table-3", responses=choices)
        self.confirm(
            "Confirm opponent Hu", claimant=2, discard="table-3", responses=choices
        )
        turn = read_json(self.path / "turn.json")
        assert turn["state"]["win"]["seat"] == 2
        assert (
            turn["timeline"][-1]["evidence"]["claim_resolution"]["responses"] == choices
        )

    def test_opponent_claim(self):
        self.start()
        self.discards["DR01"] = "2z"
        self.frame(3)
        self.confirm("Confirm discard")
        self.discards.clear()
        assert self.frame(3)["review_claim"]
        self.confirm(
            "Confirm opponent meld",
            claimant=2,
            tiles="2z 2z 2z",
            discard="table-3",
            responses={"0": "PASS", "2": "PON", "3": "PASS"},
        )
        assert self.frame()["seat"] == 2
        self.discards["DF01"] = "9p"
        assert self.frame(3)["latest"]["seat"] == 2

    def test_pon_pass_lock(self):
        self.start()
        self.discards["DR01"] = "1m"
        assert self.frame(3)["decision"]["action"] == "PON"
        self.confirm("Confirm discard")
        self.frame()
        self.confirm(
            "All players passed",
            discard="table-3",
            responses={"0": "PASS", "2": "PASS", "3": "PASS"},
        )
        self.frame()
        self.confirm("Confirm draw")
        self.discards["DF01"] = "1m"
        current = self.frame(3)
        assert current["latest"]["slot"] == "DF01"
        assert "PON" not in {row["action"] for row in current["decision"]["candidates"]}

    def test_http_origin_and_review(self):
        import io

        from scripts.play_table import CameraDebugHandler

        self.frame(3)

        def post(origin):
            body = json.dumps(
                dict(
                    action="Start hand",
                    dealer=1,
                    drawable=64,
                    sequence=0,
                    bundle=self.key,
                    reviewed=True,
                )
            ).encode()
            content = (
                f"POST /debug/key/confirm-observation HTTP/1.0\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
            ).encode() + body
            out = io.BytesIO()
            sock = SimpleNamespace(
                makefile=lambda *args: io.BytesIO(content), sendall=out.write
            )
            server = SimpleNamespace(
                advisor=self.advisor, room="/debug/key/", server_port=8833
            )
            CameraDebugHandler(sock, ("127.0.0.1", 4444), server)
            return int(out.getvalue().split()[1])

        assert post("https://example.org") == 403
        assert post("http://127.0.0.1:8833") == 200
        assert post("http://127.0.0.1:8833") == 409

    def test_kong_candidate(self):
        self.hand[-1] = "1m"
        self.start()
        self.discards["DR01"] = "1m"
        result = self.frame(3)
        assert "KONG" in {c["action"] for c in result["decision"]["candidates"]}
        json.dumps(result)

    @pytest.mark.parametrize("seat,slot", [(1, "DR08"), (2, "DF16"), (3, "DL01")])
    def test_automatic_row_opens_claims_once(self, seat, slot):
        from scripts.physical_session import atomic
        from scripts.session_scan import CHECKPOINT
        from scripts.turn_watch import TurnWatch

        self.weights = CHECKPOINT
        self.session.meta["twin_version"] = "test-version"
        atomic(self.path / "session.json", self.session.meta)
        # Recorded test doubles only. Real calibrated image checks have separate fixtures.
        self.session.twin_calibration = SimpleNamespace(
            version="test-version", verify=lambda: None
        )
        self.frame(3)
        self.confirm("Start hand", dealer=seat)
        self.frame()
        self.confirm("Confirm draw")
        self.frame(3)
        self.discards[slot] = "1z"
        view = self.frame(3)
        assert "Confirm discard" in view["actions"]
        keys = sorted(int(f.stem) for f in (self.path / "detections").glob("*.json"))[
            -6:
        ]
        watch = TurnWatch()
        state = read_json(self.path / "turn.json")["state"]
        item = dict(
            zone=slot,
            face="1z",
            confidence=0.92,
            point_mm=[20, 10, 14],
            depth=dict(spread_mm=2),
        )
        for i, stamp in enumerate(keys):
            proposal = watch.observe(
                stamp,
                [item] if i >= 3 else [],
                {slot: int(i >= 3)},
                {},
                state,
                [],
                CHECKPOINT,
            )
        scene = dict(
            stamp_ns=keys[-1],
            session=self.session.id,
            version="test-version",
            marker=dict(rms_px=0.25, survey_rms_px=0.25),
            mode="live",
            proposal=proposal,
            weights=CHECKPOINT,
        )
        assert self.advisor.observe_discard(scene) is None
        self.advisor = Advisor(self.path, True)
        self.advisor.auto_discards = True

        def paper(scan, meta):
            return dict(
                scan,
                paper_checks=[dict(slot=slot, kind="raised")]
                if int(scan["bundle"]) >= keys[3]
                else [],
            )

        self.advisor.paper = SimpleNamespace(review=paper)
        for changed in [
            dict(mode="replay"),
            dict(version="bad"),
            dict(marker={}),
            dict(stamp_ns=keys[2]),
            *[
                dict(proposal=dict(proposal, **change))
                for change in [
                    dict(slot="DX01"),
                    dict(slot="DH01"),
                    dict(slot="DF01" if seat != 2 else "DL01"),
                    dict(sequence=30),
                    dict(face="9s"),
                    dict(support=keys[:3]),
                    dict(seat=0),
                ]
            ],
        ]:
            assert self.advisor.observe_discard(dict(scene, **changed)) is None
            assert (
                read_json(self.path / "turn.json")["state"]["phase"]
                == "awaiting_discard"
            )
        assert self.advisor.observe_discard(scene) == {"saved": "table-3"}, (
            self.advisor.auto_status
        )
        assert self.advisor.observe_discard(scene) is None
        turn = read_json(self.path / "turn.json")
        assert len(turn["records"]) == 3
        assert turn["state"]["phase"] == "awaiting_response"
        assert turn["state"]["last_discard"]["seat"] == seat
        assert turn["timeline"][-1]["evidence"]["row_evidence"]["support"] == keys[-3:]
        from xlerobot_mahjong.claim_review import window

        claims = window(turn["state"], turn["records"][-1]["drawable"])
        assert claims["origin"] == seat and claims["discard"] == "table-3"
        assert claims["options"]["0"] == ["PASS", "PON"]
        self.seq = 3
        self.frame()
        with pytest.raises(ValueError, match="explicit response"):
            self.confirm("All players passed", discard="table-3", responses={})
        self.confirm(
            "All players passed",
            discard="table-3",
            responses={k: "PASS" for k in claims["options"]},
        )
        assert (
            read_json(self.path / "turn.json")["state"]["current_seat"]
            == (seat + 1) % 4
        )
