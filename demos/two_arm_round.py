"""The left-arm round, but the hu is done by BOTH arms at the same time.

Same table, same turns as demos/left_arm_round.py (left arm with the 4 mm black balls on its jaws by default, --jaw in left_arm_round). At the hu
the left arm first moves the winning tile into slot 17, then the hand is split in two halves:

  left arm:  slots 17 .. 9, from its outer end inward
  right arm: slots 8 .. 1, from the middle outward

so the arms start about half a row apart and move the same way, never toward each other. Both arms
move in the same simulation steps. Each arm plans its next push from the live tile poses as soon
as it finishes the previous one.

The right arm follows its real calibration: base at the fitted position
(configs/real_joint_map_right.yaml), IK limited to its reviewed ranges
(so101_workspace/configs/right/motion.json validated_ranges_raw), stock jaws (no screws).

    MUJOCO_GL=egl PYTHONPATH=src:.:scripts python -m demos.two_arm_round --hu-only     # hu alone
    MUJOCO_GL=egl PYTHONPATH=src:.:scripts python -m demos.two_arm_round --video       # whole round
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from demos.lack_taiwanese_turn import TurnFailed
from demos.lack_wall_turn import OperationMonitor
from demos.left_arm_round import (
    CAPS,
    ROOT,
    WIN_TILE,
    LeftRound,
    RealArmModel,
    add_round_options,
    apply_round_options,
    jaw_frame,
    round_tag,
)

RIGHT_BASE = yaml.safe_load((ROOT / "configs/real_joint_map_right.yaml").read_text())["base_position_m"]
SEGMENT_S = (0.55, 0.35, 0.5, 0.3)      # over the tile, down behind its top, push it over, up


def clamp_to_review(arm, side):
    reviewed = RealArmModel(arm=side).limits(margin=0)
    lim = arm.limits
    lim[:5, 0] = np.maximum(lim[:5, 0], reviewed[:, 0])
    lim[:5, 1] = np.minimum(lim[:5, 1], reviewed[:, 1])
    if np.any(lim[:5, 0] > lim[:5, 1]):
        raise RuntimeError(f"{side}: reviewed range does not overlap the MJCF range")


class TwoArmRound(LeftRound):
    def __init__(self, out, video, video_name="two_arm_round.mp4", right_limits="reviewed", *, settings=None):
        super().__init__(out, video, video_name, settings=settings)
        right = self.arms["right"]
        self.right_reviewed = RealArmModel(arm="right").limits(margin=0)
        self.right_limits = right_limits
        if right_limits in ("reviewed", "flex"):
            clamp_to_review(right, "right")
        if right_limits == "flex":     # what-if: reviewed ranges, but wrist_flex up to the model's top
            right.limits[3, 1] = self.scene.model.jnt_range[right.ids[3], 1]
        # "mjcf" is a sim-only what-if: the right arm may use its full model range. The report then
        # lists every joint angle it used outside its reviewed range (to check on the real arm).
        self.q_used = {"left": [], "right": []}
        park = self.scene.data.ctrl[right.aids].copy()      # parked inside the reviewed range either way
        park[:5] = np.clip(park[:5], self.right_reviewed[:, 0], self.right_reviewed[:, 1])
        self.right_park = np.clip(park, right.limits[:, 0], right.limits[:, 1])

        self.arm_gap_min = np.inf
        self.arm_contact_steps = 0
        self.table_contact_steps = 0
        m = self.scene.model
        self.side_body = {s: np.array([(m.body(i).name or "").startswith(s + "_") for i in range(m.nbody)])
                          for s in ("left", "right")}
        # Bodies used for the live arm-to-arm distance (wrist, gripper, jaw).
        self.gap_bodies = {s: [m.body(f"{s}_{b}").id for b in ("wrist", "gripper", "moving_jaw_so101_v1", "lower_arm")]
                           for s in ("left", "right")}

    def extra_cameras(self, cfg):
        super().extra_cameras(cfg)
        robot = cfg["robot"]
        robot["jaw_pins_arms"] = ["left"]          # only the left arm has the jaw balls (or screws)
        old = np.array(robot["mounts"]["right"], float)
        robot["mounts"]["right"] = list(map(float, RIGHT_BASE))
        shift = np.array(RIGHT_BASE) - old
        for part in cfg.get("mount_preview", []):  # move the right clamp with it
            if part["pos"][1] < 0:
                part["pos"] = list(np.array(part["pos"], float) + shift)

    # ---------- planning ----------
    def push_path_for(self, side, tile, seed, park):
        arm = self.arms[side]
        c = self.scene.tile_pose(tile)[:3]
        fwd = -self.axes(tile)[:, 2].copy()
        fwd[2] = 0
        fwd /= np.linalg.norm(fwd)
        start = c - 0.009 * fwd
        start[2] = 0.025
        end = start + 0.036 * fwd
        radial = c[:2] - self.scene.data.body(f"{side}_base").xpos[:2]
        radial /= np.linalg.norm(radial)
        last = None
        options = [(tilt, lean, yaw, q0) for tilt in (0, 20, 35, 50) for lean in (fwd[:2], radial)
                   for yaw in (0, 180, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150) for q0 in (seed, park)]
        for tol, (tilt, lean, yaw, q0) in [(t, o) for t in (0.003, 0.006) for o in options]:
            rot = jaw_frame(lean, tilt, yaw)
            try:
                q, path = q0, []
                for p in (np.r_[start[:2], 0.060], start, end, np.r_[end[:2], 0.060]):
                    q = arm.inverse(p, rot, seed=q, tolerance=tol)
                    q[-1] = -0.15
                    path.append(q)
                return path, tilt
            except ValueError as exc:
                last = exc
        raise TurnFailed(f"hu push unreachable for tile {tile} by the {side} arm: {last}")

    # ---------- both arms in the same steps ----------
    def watch_step(self):
        d, m = self.scene.data, self.scene.model
        g = d.contact.geom[: d.ncon]
        b = m.geom_bodyid[g]
        deep = d.contact.dist[: d.ncon] < -0.0005
        cross = (self.side_body["left"][b[:, 0]] & self.side_body["right"][b[:, 1]]) | \
                (self.side_body["right"][b[:, 0]] & self.side_body["left"][b[:, 1]])
        self.arm_contact_steps += bool(np.any(cross & deep))
        table = m.geom("table").id
        arm_any = self.side_body["left"] | self.side_body["right"]
        on_table = ((g[:, 0] == table) & arm_any[b[:, 1]]) | ((g[:, 1] == table) & arm_any[b[:, 0]])
        self.table_contact_steps += bool(np.any(on_table & deep))
        a = d.xpos[self.gap_bodies["left"]]
        c = d.xpos[self.gap_bodies["right"]]
        self.arm_gap_min = min(self.arm_gap_min, float(np.min(np.linalg.norm(a[:, None] - c[None], axis=2))))

    def run_parallel(self, next_segments, stage_text):
        """next_segments(side) -> list of (stage, q, seconds) or None when that arm is done.
        Every simulation step moves both arms along their own current segment."""
        dt = self.scene.model.opt.timestep
        active = {}
        for side in ("left", "right"):
            active[side] = {"queue": list(next_segments(side) or []), "seg": None, "done": False}
        while True:
            for side, st in active.items():
                arm = self.arms[side]
                if st["seg"] is None and not st["done"]:
                    if not st["queue"]:
                        more = next_segments(side)
                        if not more:
                            st["done"] = True
                            continue
                        st["queue"] = list(more)
                    stage, q, sec = st["queue"].pop(0)
                    start = self.scene.data.ctrl[arm.aids].copy()
                    arm.validate(q)
                    # Same check as move_joints (table, and the other arm where it is now). The other
                    # arm is moving too, so watch_step also checks arm-to-arm contact every step.
                    if not arm.collision_free(start, q):
                        raise TurnFailed(f"{side} arm: '{stage}' would hit the table or the other arm")
                    counts = np.abs(q - start) * 4096 / (2 * np.pi)
                    self.moves.append((f"{self.phase} ({side} arm)", float(sec), float(counts[:5].max()), float(counts[5])))
                    if not stage.startswith("park"):
                        self.q_used[side].append(np.asarray(q, float)[:5])
                    st["seg"] = {"stage": stage, "start": start, "q": np.asarray(q, float), "n": max(1, round(sec / dt)), "i": 0}
                    st["stage"] = stage
            if all(st["done"] for st in active.values()):
                return
            for side, st in active.items():
                seg = st["seg"]
                if seg is None:
                    continue
                seg["i"] += 1
                t = seg["i"] / seg["n"]
                self.scene.data.ctrl[self.arms[side].aids] = seg["start"] + t * t * (3 - 2 * t) * (seg["q"] - seg["start"])
                if seg["i"] >= seg["n"]:
                    st["seg"] = None
            mujoco.mj_step(self.scene.model, self.scene.data)
            self.watch_step()
            self.capture(" | ".join(f"{s}: {st.get('stage', '')}" for s, st in active.items() if not st["done"]) or stage_text)

    # ---------- hu ----------
    def hu(self, drawn, move_in=True):
        self.phase = "hu"
        self.caption = f"Robot: {self.identities[drawn]} completes the hand. HU! (self-drawn)"
        self.hold("hu declared", 1.5)
        self.hand[17] = drawn
        if move_in:
            self.close_gap(17, np.array(self.scene.config["spare_slot_pose"]))
        self.phase = "hu pushes"
        self.caption = "Robot: HU! both arms push the hand face up"
        left_slots = [k for k in sorted(self.hand, reverse=True) if k >= 9]     # 17 .. 9, outer end inward
        right_slots = [k for k in sorted(self.hand, reverse=True) if k < 9]     # 8 .. 1, middle outward
        todo = {"left": [self.hand[k] for k in left_slots], "right": [self.hand[k] for k in right_slots]}
        order = todo["left"] + todo["right"]
        standing_before = {t: self.axes(t)[2, 1] > 0.9 for t in order}
        knocked_early, tilts, who = [], {}, {}
        park = {"left": self.park, "right": self.right_park}
        last_q = {s: self.scene.data.ctrl[self.arms[s].aids].copy() for s in ("left", "right")}
        count = {"left": 0, "right": 0}
        self.arm.on_step = None

        def next_segments(side):
            if not todo[side]:
                if count[side] >= 0:          # one park move after the last push
                    count[side] = -1
                    return [("park", park[side], 1.2)]
                return None
            tile = todo[side].pop(0)
            if self.axes(tile)[2, 1] < 0.9 and standing_before[tile]:
                knocked_early.append(self.identities[tile])
            path, tilt = self.push_path_for(side, tile, last_q[side], park[side])
            last_q[side] = path[-1]
            first = count[side] == 0
            count[side] += 1
            tilts[self.identities[tile]] = tilt
            who[self.identities[tile]] = side
            secs = (0.9 if first else SEGMENT_S[0],) + SEGMENT_S[1:]
            name = self.identities[tile]
            return [(f"{stage} {name}", q, s) for stage, q, s in
                    zip(("over", "down behind", "push", "up from"), path, secs, strict=True)]

        t0 = self.scene.data.time
        self.run_parallel(next_segments, "hu")
        self.hu_push_seconds = self.scene.data.time - t0
        monitor = OperationMonitor(self.scene, self.arm, order[0], self.capture)
        monitor.settle(0.8)
        faces = {self.identities[t]: round(float(self.axes(t)[2, 2]), 3) for t in order}
        ok = all(v > 0.95 for v in faces.values()) and self.arm_contact_steps == 0
        rec = {"operation": "hu: both arms push the hand face up", "face_up_alignment": faces, "pushed_by": who,
               "jaw_tilt_deg": tilts, "knocked_before_its_push": knocked_early,
               "push_phase_sim_s": round(self.hu_push_seconds, 1),
               "closest_arm_bodies_mm": round(1000 * self.arm_gap_min, 1),
               "arm_arm_contact_steps": self.arm_contact_steps,
               "right_limits": self.right_limits, "right_outside_review_rad": self.outside_review(), "arm_table_contact_steps": self.table_contact_steps,
               "success": bool(ok)}
        self.report["operations"].append(rec)
        print(json.dumps(rec), flush=True)
        if not ok:
            raise TurnFailed("hu: not every tile ended face up" if self.arm_contact_steps == 0 else "hu: the arms touched")
        self.caption = "HU! 123m 567m 234p 789p 345s 99s + flower 3f (self-drawn)"
        self.hold("hand shown", 3.0)

    def outside_review(self):
        """Per joint, how far the right arm's commanded angles went past its reviewed range."""
        if not self.q_used["right"]:
            return {}
        q = np.array(self.q_used["right"])
        lo, hi = self.right_reviewed[:, 0], self.right_reviewed[:, 1]
        names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
        out = {}
        for i, n in enumerate(names):
            below, above = float(lo[i] - q[:, i].min()), float(q[:, i].max() - hi[i])
            if below > 1e-4 or above > 1e-4:
                out[n] = {"used": [round(float(q[:, i].min()), 3), round(float(q[:, i].max()), 3)],
                          "reviewed": [round(float(lo[i]), 3), round(float(hi[i]), 3)],
                          "used_raw": [round(float(v)) for v in self.to_raw(i, q[:, i].min(), q[:, i].max())]}
        return out

    def to_raw(self, i, a, b):
        m = RealArmModel(arm="right")
        return sorted([m.zero[i] + m.sign[i] * a * 4096 / (2 * np.pi), m.zero[i] + m.sign[i] * b * 4096 / (2 * np.pi)])

    def hu_only(self):
        """Skip the turns: put the winning tile straight into spare slot 17, then the two-arm hu."""
        s = self.scene
        try:
            tile = next(t for t in self.wall if self.identities[t] == WIN_TILE)
            s.set_tile_pose(tile, np.array(s.config["spare_slot_pose"], float))
            self.wall.remove(tile)
            mujoco.mj_forward(s.model, s.data)
            s.step(0.4)
            t0 = s.data.time
            self.hu(tile, move_in=False)
            self.report["sim_seconds"] = {"hu": round(s.data.time - t0, 1)}
            self.report["success"] = True
        except (TurnFailed, ValueError, RuntimeError) as exc:
            import traceback

            self.report["error"] = str(exc)
            self.report["traceback"] = traceback.format_exc(limit=6)
            print(self.report["traceback"], flush=True)
        finally:
            self.report["timing"] = self.timing()
            if self.writer is not None:
                self.writer.release()
            import cv2

            for camera, name in (("game_view", "hu_only_view"), ("top_down", "hu_only_top_down")):
                cv2.imwrite(str(self.out / f"{name}.png"), cv2.cvtColor(s.rgb(camera, 1600, 1200), cv2.COLOR_RGB2BGR))
            (self.out / "hu_only_result.json").write_text(json.dumps(self.report, indent=2, default=float) + "\n")
            s.close()
        return self.report


def parallel_real_time(timing):
    """The two arms run at the same time: the hu takes as long as the slower arm."""
    out = {}
    for c in CAPS:
        key = f"real_min_s_at_{c}"
        arms = [v[key] for k, v in timing.items() if k.startswith("hu pushes (")]
        if arms:
            out[f"hu_pushes_{key}"] = round(max(arms), 1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/two_arm_round")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--hu-only", action="store_true", help="skip the turns, only the two-arm hu")
    parser.add_argument("--right-limits", choices=("reviewed", "flex", "mjcf"), default="reviewed",
                        help="sim-only what-ifs (reported): flex = reviewed but wrist_flex to the model top, mjcf = whole model range")
    add_round_options(parser)
    args = parser.parse_args()
    apply_round_options(args)
    if args.jaw != "ball4" or args.flip != "arc" or args.wall_grip_mm is not None:
        args.output_dir = args.output_dir / round_tag(args)     # keeps the 11-28 default-jaw outputs where they were
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = "two_arm_hu.mp4" if args.hu_only else "two_arm_round.mp4"
    if args.right_limits != "reviewed":
        args.output_dir = args.output_dir / f"right_{args.right_limits}"
        args.output_dir.mkdir(parents=True, exist_ok=True)
    game = TwoArmRound(args.output_dir, args.video, name, args.right_limits)
    report = game.hu_only() if args.hu_only else game.run()
    report["parallel_real_time"] = parallel_real_time(report.get("timing", {}))
    print(json.dumps({k: report.get(k) for k in ("success", "error", "sim_seconds", "timing", "parallel_real_time")}, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
