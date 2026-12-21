"""MuJoCo stand-in for the real two arm table on HUBOT_CONNECTED_WALL.pdf (2026-12-15).

The user asked to see every demo feature in simulation first, driven only by the real perception
(YOLO on the overhead D435i, fit_tile_wrist and layout_register on the wrist cameras) and the real
motion code. So the real code runs unchanged against this simulator:

  * SimArmClient answers the so101_workspace arm_server JSON commands (it takes grasp_tile.ArmClient's
    place), with the arm's real motion.json limits, speeds and ranges.
  * SimFeed gives the overhead RGB and the wrist cameras at their real size with their real lens
    (camera matrix and distortion), rendered from where the TRUE arm puts the camera.
  * The planner and perception use the BELIEF RealArmModel, as on the real table. The scene moves the
    arm with a TRUTH model, which may carry an injected error (base shift, camera mount turn).

Simplifications (said plainly in every report): tiles are kinematic. A tile follows the jaws once they
close on it and lies flat on whatever is under it when they open. Arm contact with the table or tiles
comes from the MuJoCo collision shapes of the SO-101. Simulator truth is used only for scoring and for
the scripted human helper, never by the robot code.

Table frame (mm, as everywhere in the project): origin at the marker centre, +x away from HuBot,
+y to HuBot's left. x = from_HuBot - 275, y = 275 - from_left.
"""

import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts import layout_variant  # noqa: E402
from scripts.commission_table import Survey  # noqa: E402
from scripts.connected_wall import TABLE_SHEET, marks  # noqa: E402
from scripts.discard_layout import positions  # noqa: E402
from scripts.real_arm_model import ARM, CPR, MJ_TO_CV, WS, RealArmModel  # noqa: E402
from xlerobot_mahjong.robot_appearance import apply_robot_appearance  # noqa: E402
from xlerobot_mahjong.scene import face_texture, rounded_box_points  # noqa: E402

TILE_MM = np.array([22.0, 30.0, 14.0])        # body x across, y along the long axis, z thickness (face on +z)
BACK_MM = 6.0                                 # green back layer
TEX_PX_PER_MM = 4
SHEET_MM = 550.0
SURVEY_POSE = ROOT / "outputs/lack_d435i/table_20261214_170338_034161/marker_pose.json"   # live survey fba8b480
SURVEY_JSON = ROOT / "outputs/integration/survey.json"
LENS = {"right": ROOT / "configs/wrist_camera_right.json", "left": ROOT / "configs/wrist_camera.json"}
MOTION = {"right": "configs/right/motion.json", "left": "configs/motion.json"}
POSES = {"right": "configs/right/poses.json", "left": "configs/poses.json"}
REST_RAW = {   # where each real arm sits at rest (right: enable reply of run 20261215-013924-dry)
    "right": {"shoulder_pan": 2011, "shoulder_lift": 839, "elbow_flex": 2666, "wrist_flex": 1984,
              "wrist_roll": 2172, "gripper": 1923},
}
CONTACT_DEPTH_M = 0.0005     # penetration that counts as touching
JAW_PAD_MM = {"left": 4.0, "right": 0.0}   # 4 mm balls on the left jaws (user's choice 2026-11-28); right: plain jaws
HINGE_END_MM = 10.0          # a pinch this close to a flat tile's end turns it about its far bottom edge (the flip)
HINGE_SLIP_MM = 6.0          # pinch point further than this from where the hinge allows: the tile slips out
IGNORE_BODIES = ("base", "shoulder")   # sit on the table by design
OUT = ROOT / "outputs/connected_sim"
# Tip model (2026-12-15, hu reveal): a standing tile pushed on a broad face turns about its far bottom edge.
TIP_FALL_DEG = float(np.degrees(np.arctan2(TILE_MM[2], TILE_MM[1])))   # 25 deg: centre of mass over the edge
TIP_MIN_DEPTH_M = 0.0002     # arm penetration into a standing tile that counts as a push
TIP_MAX_STEP_RAD = 0.12      # largest turn per resolution pass
TIP_PASSES = 60


def cell_table_xy(from_left, from_hubot):
    return np.array([from_hubot - 275.0, 275.0 - from_left])


CELLS = {k: dict(xy=cell_table_xy(fl, fh), width=w, depth=d) for k, fl, fh, w, d in [*marks(), *positions()]}


# Printed sheet ------------------------------------------------------------------------------------
# One texture per print (connected_wall.TABLE_SHEET) and layout variant (scripts/layout_variant.py), rendered on first use.
SHEET_PRINT = ROOT / ("outputs/connected_sim/cache/sheet_print" + ("" if TABLE_SHEET == "exposed" else f"_{TABLE_SHEET}") +
                      (f"_{layout_variant.name()}" if layout_variant.name() else "") + ".png")
if not SHEET_PRINT.exists():
    import subprocess
    SHEET_PRINT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["/usr/bin/python3", "-m", "scripts.render_connected_sheet", str(SHEET_PRINT), "4"],
                   cwd=ROOT, check=True)


def sheet_image(s=TEX_PX_PER_MM):
    """The printed layout as an RGB image. Column = from_left, row = 550 - from_HuBot (so image up is
    table +x, image right is table -y). Uses the real full-size print (HUBOT_CONNECTED_A4 content) when
    rendered, else plain outlines."""
    n = int(SHEET_MM * s)
    if SHEET_PRINT.exists():
        img = cv2.cvtColor(cv2.imread(str(SHEET_PRINT)), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
        img = np.repeat(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None], 3, -1)   # printed in greyscale
        img = (img.astype(np.float32) * (np.array([226, 222, 214]) / 255.0)).astype(np.uint8)   # paper, not pure white
    else:
        img = np.full((n, n, 3), (226, 222, 214), np.uint8)
        for k, fl, fh, w, d in marks():
            c0, c1 = (fl - w / 2) * s, (fl + w / 2) * s
            r0, r1 = (SHEET_MM - fh - d / 2) * s, (SHEET_MM - fh + d / 2) * s
            cv2.rectangle(img, (int(round(c0)), int(round(r0))), (int(round(c1)), int(round(r1))), (35, 35, 35), 2)
    # Marker 0 (DICT_4X4_50), 96 mm black square at the centre. Marker +Y (image up) = table +x,
    # marker +X (image right) = table -y (d435i_table_pose.TABLE_TO_MARKER): pasted unrotated.
    side = int(96 * s)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, side)
    c = n // 2
    cv2.rectangle(img, (c - side // 2 - 8 * s, c - side // 2 - 8 * s), (c + side // 2 + 8 * s, c + side // 2 + 8 * s),
                  (232, 230, 226), -1)
    img[c - side // 2:c - side // 2 + side, c - side // 2:c - side // 2 + side] = np.repeat(marker[..., None], 3, -1)
    return img


# Lens model ---------------------------------------------------------------------------------------
class Lens:
    """Render with a square-pixel pinhole on a larger canvas, then remap to the real K and distortion."""

    def __init__(self, K, dist, size, margin=1.3):
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float).ravel()
        self.size = tuple(size)                       # (w, h)
        w, h = self.size
        self.f = float(self.K[1, 1])
        self.canvas = (int(np.ceil(w * margin / 16) * 16), int(np.ceil(h * margin / 16) * 16))
        self.fovy = float(np.degrees(2 * np.arctan(self.canvas[1] / 2 / self.f)))
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        pts = np.stack([u.ravel(), v.ravel()], -1).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pts, self.K, self.dist).reshape(h, w, 2)
        W, H = self.canvas
        self.map_x = (self.f * n[..., 0] + (W - 1) / 2).astype(np.float32)
        self.map_y = (self.f * n[..., 1] + (H - 1) / 2).astype(np.float32)

    def apply(self, canvas_img):
        return cv2.remap(canvas_img, self.map_x, self.map_y, cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def mj_quat_from_cv(R_cv):
    """MuJoCo camera orientation (looks along -z, y up) from an OpenCV camera rotation (columns = axes)."""
    q = Rotation.from_matrix(R_cv @ MJ_TO_CV).as_quat()     # x, y, z, w
    return np.r_[q[3], q[:3]]


# Scene -------------------------------------------------------------------------------------------
class ConnectedSim:
    def __init__(self, tiles, *, truth_error=None, arms=("right", "left"), out=OUT, video_dt=0.5, tip_physics=False):
        """tiles: list of dict(name, identity, xy (mm), z (mm, centre), pose: 'down'|'up'|'stand', yaw (deg of
        the long axis), facing (deg, stand only: direction the face looks)). truth_error: per arm
        dict(base_mm=[dx, dy, dz], mount_deg=[rx, ry, rz], mount_mm=[x, y, z], zero_counts=[5 joints]). tip_physics: an arm pressing on the broad face
        of a standing tile turns it about its far bottom edge (resolve_pushes) instead of counting as a
        collision; off by default so the earlier connected demos replay unchanged."""
        self.tip_physics = tip_physics
        self.tips = {}          # tile index -> tip state (pivot, axis, start pose, angle)
        self.tip_events = []    # tiles that fell (scoring and the report)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.survey = json.loads(SURVEY_JSON.read_text())
        self.overhead_survey = Survey(SURVEY_POSE)
        self.belief, self.truth, self.motion, self.poses = {}, {}, {}, {}
        for arm in arms:
            self.belief[arm] = self.belief_model(arm)
            t = self.belief_model(arm)
            err = (truth_error or {}).get(arm) or {}
            t.base = t.base + np.asarray(err.get("base_mm", [0, 0, 0]), float) / 1000
            if err.get("mount_deg"):
                t.mount_R = Rotation.from_euler("xyz", err["mount_deg"], degrees=True).as_matrix() @ t.mount_R
            if err.get("mount_mm"):          # camera mount translation error, camera frame (2026-12-15 calibration tests)
                t.mount_t = t.mount_t + np.asarray(err["mount_mm"], float) / 1000
            if err.get("zero_counts"):       # joint zero errors (counts), shoulder_pan .. wrist_roll
                t.zero = t.zero + np.asarray(err["zero_counts"], float)
            self.truth[arm] = t
            self.motion[arm] = json.loads((WS / MOTION[arm]).read_text())
            self.motion[arm]["validated_ranges_raw"].update({j: list(v) for j, v in RANGE_OVERRIDE.get(arm, {}).items()})
            self.poses[arm] = json.loads((WS / POSES[arm]).read_text())
        self.truth_error = truth_error or {}
        self.arms = arms
        self.tile_specs = tiles
        self._build()
        self.raw = {}
        for arm in arms:
            rest = dict(REST_RAW.get(arm) or self.poses[arm]["rest_folded"]["raw"])
            rest.setdefault("gripper", self.motion[arm]["validated_ranges_raw"]["gripper"][0] + 5)
            self.raw[arm] = rest
        self.held = {arm: [] for arm in arms}      # [(tile index, 4x4 pose in the gripper frame | hinge dict)]
        self.clock = 0.0                            # robot seconds (real speeds), for time estimates
        self.video_dt, self._next_frame = video_dt, 0.0
        self.frames = []
        self.notes = []
        self.disturbed = []     # tiles an arm pressed into (contact stops and jaw motions): scoring only
        self.lenses = {"overhead": Lens(self.overhead_survey.K, np.zeros(5), (1280, 720))}
        for arm in arms:
            lens = json.loads(LENS[arm].read_text())
            self.lenses[arm] = Lens(lens["camera_matrix"], lens["distortion_coefficients"], (1280, 720))
        self._renderers = {}
        self.apply()

    def belief_model(self, arm):
        """What the real code uses: the installed joint map with the camera survey's nominal base
        (web_motion._model)."""
        m = RealArmModel(arm=arm)
        m.ranges.update({j: tuple(v) for j, v in RANGE_OVERRIDE.get(arm, {}).items()})
        if not m.calibration_file:     # as web_motion._model: a calibrated set keeps its own base
            m.base = np.array(self.survey["arms"][arm]["nominal_table_from_base"], float)[:3, 3] / 1000
        return m

    def _build(self):
        spec = mujoco.MjSpec()
        spec.compiler.degree = False
        spec.option.timestep = 0.002
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1792, 960
        spec.visual.map.znear = 0.004
        spec.stat.extent = 1.0
        spec.stat.center = [0, 0, 0.1]
        spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
        spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
        wb = spec.worldbody
        wb.add_light(pos=[0.1, 0.0, 1.2], dir=[0, 0, -1], diffuse=[0.45, 0.45, 0.45], castshadow=True)
        # Table and printed sheet.
        wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.45, 0.45, 0.01], pos=[0, 0, -0.0102],
                    rgba=[0.55, 0.42, 0.30, 1], contype=2, conaffinity=1)
        cache = self.out / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        sheet = cache / "sheet.png"
        cv2.imwrite(str(sheet), cv2.cvtColor(self._sheet_for_texture(), cv2.COLOR_RGB2BGR))
        spec.add_texture(name="sheet", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(sheet))
        mat = spec.add_material(name="sheet", texrepeat=[1, 1], texuniform=False)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "sheet"
        wb.add_geom(name="sheet", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.275, 0.275, 0.01], pos=[0, 0, 0],
                    material="sheet", contype=0, conaffinity=0)
        # Overhead D435i RGB from the live survey (table from camera).
        s = self.overhead_survey
        R_cv, p = s.R.T, -s.R.T @ s.t / 1000
        lens = Lens(s.K, np.zeros(5), (1280, 720))
        wb.add_camera(name="overhead", pos=p.tolist(), quat=mj_quat_from_cv(R_cv).tolist(), fovy=lens.fovy)
        # Wrist cameras ride on mocap bodies placed at the TRUE camera pose before each render.
        for arm in self.arms:
            L = json.loads(LENS[arm].read_text())
            lens = Lens(L["camera_matrix"], L["distortion_coefficients"], (1280, 720))
            b = wb.add_body(name=f"{arm}_cam", mocap=True)
            b.add_camera(name=f"{arm}_wrist", fovy=lens.fovy)
        # A viewer camera for the videos.
        wb.add_camera(name="side", pos=[-0.15, -0.75, 0.62], xyaxes=[1, 0, 0, 0, 0.62, 0.78], fovy=50)
        # Tiles.
        half = TILE_MM / 2000
        corner = 0.0015
        cut = half[2] - BACK_MM / 1000      # face side above the cut (local +z), back below
        spec.add_mesh(name="tile_front", uservert=[float(v) for v in rounded_box_points(half, corner, (-cut, half[2])).split()])
        spec.add_mesh(name="tile_back", uservert=[float(v) for v in
                                                   rounded_box_points(half + 0.00002, corner, (-half[2] - 0.00002, -cut)).split()])
        pr = [min(0.98 * h, h - corner) for h in half[:2]]
        for ident in sorted({t["identity"] for t in self.tile_specs}):
            spec.add_texture(name="face_" + ident, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(face_texture(ident)))
            m = spec.add_material(name="face_" + ident)
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "face_" + ident
        self.tile_names = []
        for i, t in enumerate(self.tile_specs):
            b = wb.add_body(name=f"tile_{i}", mocap=True)
            b.add_geom(name=f"tile_{i}_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=half.tolist(), group=3,
                       contype=2, conaffinity=1, rgba=[1, 1, 1, 0])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tile_front", rgba=[0.95, 0.94, 0.89, 1],
                       contype=0, conaffinity=0)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tile_back", rgba=[0.36, 0.56, 0.30, 1],
                       contype=0, conaffinity=0)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[pr[0], pr[1], 0.0001], pos=[0, 0, half[2] + 0.0001],
                       material="face_" + t["identity"], contype=0, conaffinity=0)
            self.tile_names.append(t["name"])
        # Arms at their TRUE base (identity orientation, as RealArmModel assumes).
        assets = ROOT / "assets/robots/robotstudio_so101"
        for arm in self.arms:
            a = mujoco.MjSpec.from_file(str(assets / "so101.xml"))
            apply_robot_appearance(a, assets / "assets")
            frame = wb.add_frame(pos=self.truth[arm].base.tolist())
            spec.attach(a, frame=frame, prefix=arm + "_")
            for g in spec.body(f"{arm}_camera_mount").geoms:
                g.group = 5   # the camera housing: drawn in the overview cameras, not by the wrist camera itself
        self.m = spec.compile()
        self.show_all = mujoco.MjvOption()
        self.show_all.geomgroup[5] = 1
        self.d = mujoco.MjData(self.m)
        self.qadr = {arm: [self.m.joint(f"{arm}_{j}").qposadr[0] for j in ARM] for arm in self.arms}
        self.gadr = {arm: self.m.joint(f"{arm}_gripper").qposadr[0] for arm in self.arms}
        self.cam_mocap = {arm: self.m.body(f"{arm}_cam").mocapid[0] for arm in self.arms}
        self.tile_mocap = [self.m.body(f"tile_{i}").mocapid[0] for i in range(len(self.tile_specs))]
        self.tile_geom = {self.m.geom(f"tile_{i}_box").id: i for i in range(len(self.tile_specs))}
        self.table_geoms = {self.m.geom("table").id}
        self.arm_of_body = {}
        self.any_arm_body = {}     # every body of each arm, base and shoulder included (arm to arm contacts)
        for b in range(self.m.nbody):
            name = self.m.body(b).name
            for arm in self.arms:
                if name.startswith(arm + "_"):
                    self.any_arm_body[b] = arm
                    if name[len(arm) + 1:] not in IGNORE_BODIES:
                        self.arm_of_body[b] = arm
        for i, t in enumerate(self.tile_specs):
            self.set_tile(i, *self.spec_pose(t))

    SHEET_ROT90, SHEET_FLIP = 3, False   # checked 2026-12-15: survey outlines and ArUco corners line up

    def _sheet_for_texture(self):
        img = sheet_image()
        if self.SHEET_FLIP:
            img = img[:, ::-1]
        return np.ascontiguousarray(np.rot90(img, k=self.SHEET_ROT90))

    # Tile poses ------------------------------------------------------------------------------------
    @staticmethod
    def spec_pose(t):
        """(centre m, rotation) for a tile spec."""
        yaw = np.deg2rad(t.get("yaw", 90.0) - 90.0)
        Rz = Rotation.from_euler("z", yaw).as_matrix()
        pose = t.get("pose", "down")
        if pose == "up":
            R, zc = Rz, 7.0
        elif pose == "down":
            R, zc = Rz @ Rotation.from_euler("y", np.pi).as_matrix(), 7.0
        else:   # standing on a 22 mm edge? no: on its 22 x 14 end, long axis up, face toward `facing`
            f = np.deg2rad(t.get("facing", 180.0))
            zl = np.array([np.cos(f), np.sin(f), 0.0])
            yl = np.array([0.0, 0.0, 1.0])
            R, zc = np.column_stack([np.cross(yl, zl), yl, zl]), 15.0
        z = t.get("z", zc)
        return np.r_[np.asarray(t["xy"], float), z] / 1000, R

    def set_tile(self, i, pos, R):
        self.d.mocap_pos[self.tile_mocap[i]] = pos
        q = Rotation.from_matrix(R).as_quat()
        self.d.mocap_quat[self.tile_mocap[i]] = [q[3], q[0], q[1], q[2]]

    def tile_pose(self, i):
        q = self.d.mocap_quat[self.tile_mocap[i]]
        return self.d.mocap_pos[self.tile_mocap[i]].copy(), Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()

    def tile_index(self, name):
        return self.tile_names.index(name)

    def tile_state(self, i):
        """Plain description for scoring: centre mm, long axis yaw, 'up' / 'down' / 'stand'."""
        p, R = self.tile_pose(i)
        z = R[:, 2]
        state = "up" if z[2] > 0.7 else "down" if z[2] < -0.7 else "stand"
        yaw = float(np.degrees(np.arctan2(R[1, 1], R[0, 1])))
        return dict(name=self.tile_names[i], identity=self.tile_specs[i]["identity"], xyz_mm=(p * 1000).round(1).tolist(),
                    yaw_deg=round(yaw, 1), state=state)

    # Arms ------------------------------------------------------------------------------------------
    def apply(self):
        """Arm joints from raw counts through the TRUTH model, held tiles follow the jaws, forward kinematics."""
        for arm in self.arms:
            t = self.truth[arm]
            self.d.qpos[self.qadr[arm]] = t.q(self.raw[arm])
            self.d.qpos[self.gadr[arm]] = t.gripper_sign * (self.raw[arm]["gripper"] - t.gripper_zero) / CPR
        mujoco.mj_kinematics(self.m, self.d)
        for arm in self.arms:
            if self.held[arm]:
                G = self.gripper_T(arm)
                keep = []
                for i, rel in self.held[arm]:
                    if isinstance(rel, dict):
                        if self.hinge_follow(arm, i, rel):
                            keep.append((i, rel))
                        continue
                    T = G @ rel
                    self.set_tile(i, T[:3, 3], T[:3, :3])
                    keep.append((i, rel))
                self.held[arm] = keep
        mujoco.mj_forward(self.m, self.d)

    def jaw_mid(self, arm):
        t = self.truth[arm]
        f, m = t.jaw_tips(t.q(self.raw[arm]), self.raw[arm]["gripper"])
        return (f + m) / 2

    def hinge_follow(self, arm, i, h):
        """A lightly pinched end turns the tile about its far bottom edge (validated with balls in the physics
        sim, 2026-11-28). The angle follows the pinch point; a pinch that leaves the hinge circle loses the tile."""
        v = self.jaw_mid(arm) - h["H"]
        vu, vz, vw = v @ h["d"], v[2], v @ h["n"]
        r0 = np.hypot(h["a_u"], h["a_z"])
        slip = max(abs(np.hypot(vu, vz) - r0), abs(vw - h["a_w"])) * 1000
        th = float(np.arctan2(vz, vu) - np.arctan2(h["a_z"], h["a_u"]))
        th = float(np.clip(th, 0.0, np.radians(100)))
        h["theta"] = th
        Rt = Rotation.from_rotvec(h["n"] * th).as_matrix()
        self.set_tile(i, h["H"] + Rt @ (h["p0"] - h["H"]), Rt @ h["R0"])
        if slip > HINGE_SLIP_MM:
            self.note(f"{arm}: {self.tile_names[i]} slipped out of the pinch at {np.degrees(th):.0f} deg ({slip:.1f} mm)")
            self.hinge_release(i, h)
            return False
        return True

    def hinge_release(self, i, h):
        """Let go of a hinged tile: past 80 deg it stays on its end, otherwise it falls back flat."""
        th = h.get("theta", 0.0)
        final = np.radians(90) if np.degrees(th) >= 80 else 0.0
        Rt = Rotation.from_rotvec(h["n"] * final).as_matrix()
        self.set_tile(i, h["H"] + Rt @ (h["p0"] - h["H"]), Rt @ h["R0"])
        return f"{'stands on its end' if final else 'fell back flat'} (let go at {np.degrees(th):.0f} deg)"

    # Tip model ------------------------------------------------------------------------------------
    def _tip_pose(self, i, st, theta):
        Rt = Rotation.from_rotvec(st["a"] * theta).as_matrix()
        self.set_tile(i, st["H"] + Rt @ (st["p0"] - st["H"]), Rt @ st["R0"])
        st["theta"] = theta

    def _tip_state(self, i, push_dir):
        """Tip state for a standing tile pushed along push_dir (unit, from the arm into the tile), or None
        when the push is not on a broad face (narrow side, top, or a tile that is not standing)."""
        st = self.tips.get(i)
        if st is not None:
            if st.get("fallen"):
                return None
            return st if (push_dir[:2] @ st["d"][:2]) > 0.3 else None
        p, R = self.tile_pose(i)
        if abs(R[2, 1]) < 0.9:                      # long axis not vertical: not a standing tile
            return None
        h = np.hypot(*push_dir[:2])
        thin = R[:, 2].copy()
        thin[2] = 0
        thin /= np.linalg.norm(thin)
        if h < 0.5 or abs(push_dir[:2] @ thin[:2]) / h < 0.6:
            return None
        d = thin * np.sign(push_dir[:2] @ thin[:2])
        bottom = p[2] - TILE_MM[1] / 2000
        H = np.r_[p[:2] + d[:2] * TILE_MM[2] / 2000, bottom]
        st = dict(H=H, a=np.cross([0.0, 0.0, 1.0], d), d=d, p0=p.copy(), R0=R.copy(), theta=0.0, fallen=False)
        self.tips[i] = st
        return st

    def _arm_presses(self, i):
        for c in self.d.contact[:self.d.ncon]:
            if c.dist > -TIP_MIN_DEPTH_M:
                continue
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if self.tile_geom.get(b) == i and self.arm_of_body.get(self.m.geom_bodyid[a]) is not None:
                    return True
        return False

    def resolve_pushes(self):
        """Arm geoms pressing on the broad face of a standing tile turn it about its far bottom edge just far
        enough to stop pressing. Past TIP_FALL_DEG the tile falls flat (on its back when pushed from the face
        side, so face up); a tile left leaning below that angle falls back upright. Kinematic, like the rest
        of this simulator: no tile mass, no bounce, no slide. The deepest contact decides, except that one
        pointing straight up or down cannot tip a tile and does not hide a push on the face (2026-12-16: a 0.8 mm
        touch on the top edge hid a 0.77 mm push). A contact on the narrow side still blocks the tipping, and
        whatever presses afterwards is reported by touching()."""
        if not self.tip_physics:
            return
        held = {i for arm in self.arms for i, _ in self.held[arm]}
        for i, st in self.tips.items():                    # a leaning tile falls back until it rests on the arm
            if st["fallen"] or st["theta"] <= 0 or i in held:
                continue
            th = st["theta"]
            while th > 0:
                th2 = max(0.0, th - np.radians(1.0))
                self._tip_pose(i, st, th2)
                mujoco.mj_forward(self.m, self.d)
                if self._arm_presses(i):
                    self._tip_pose(i, st, th)
                    mujoco.mj_forward(self.m, self.d)
                    break
                th = th2
        for _ in range(TIP_PASSES):
            worst = {}
            for c in self.d.contact[:self.d.ncon]:
                if c.dist > -TIP_MIN_DEPTH_M:
                    continue
                for a, b, sgn in ((c.geom1, c.geom2, 1.0), (c.geom2, c.geom1, -1.0)):
                    arm = self.arm_of_body.get(self.m.geom_bodyid[a])
                    i = self.tile_geom.get(b)
                    if arm is None or i is None or i in held:
                        continue
                    if np.hypot(c.frame[0], c.frame[1]) < 0.3:
                        continue
                    if -c.dist > worst.get(i, (0.0,))[0]:
                        worst[i] = (-c.dist, np.array(c.pos), sgn * np.array(c.frame[:3]), arm)
            moved = False
            for i, (depth, pos, n, arm) in worst.items():
                st = self._tip_state(i, n)
                if st is None:
                    continue
                lever = max(pos[2] - st["H"][2], 0.005)
                th = st["theta"] + float(np.clip(1.5 * depth / lever, 0.002, TIP_MAX_STEP_RAD))
                if np.degrees(th) >= TIP_FALL_DEG:
                    self._tip_pose(i, st, np.pi / 2)
                    st["fallen"] = True
                    p, R = self.tile_pose(i)
                    under = support_top_mm(self, i, p[:2] * 1000)
                    if under > 0:                            # landed on another tile
                        self.set_tile(i, np.r_[p[:2], (under + TILE_MM[2] / 2) / 1000], R)
                    face = "face up" if R[2, 2] > 0.7 else "face down" if R[2, 2] < -0.7 else "on its side"
                    self.tip_events.append(dict(t=round(self.clock, 1), tile=self.tile_names[i], arm=arm, result=face,
                                                landed_on_tile=bool(under > 0), xyz_mm=(p * 1000).round(1).tolist()))
                    self.note(f"{arm}: {self.tile_names[i]} tipped over, {face}" + (" ON ANOTHER TILE" if under > 0 else ""))
                else:
                    self._tip_pose(i, st, th)
                moved = True
            if not moved:
                break
            mujoco.mj_forward(self.m, self.d)

    def gripper_T(self, arm):
        b = self.m.body(f"{arm}_gripper").id
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[b].reshape(3, 3)
        T[:3, 3] = self.d.xpos[b]
        return T

    def touching(self, arm, ignore_tiles=(), depths=False):
        """[(arm body, other)] for every arm geom pressing into the table, a tile or the other arm
        (with depths=True: {(arm body, other): deepest penetration m})."""
        out, deep = [], {}
        for c in self.d.contact[:self.d.ncon]:
            if c.dist > -CONTACT_DEPTH_M:
                continue
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                ba = self.m.geom_bodyid[a]
                other = self.any_arm_body.get(self.m.geom_bodyid[b])
                if self.arm_of_body.get(ba) != arm:
                    # base and shoulder sit on the table by design, but they can still meet the other arm
                    # (2026-12-15: the left camera mount reaches the right shoulder at H03)
                    if not (self.any_arm_body.get(ba) == arm and other is not None and other != arm):
                        continue
                if b in self.table_geoms:
                    pair = (self.m.body(ba).name, "table")
                elif other is not None and other != arm:     # the other arm (2026-12-15, hu reveal)
                    pair = (self.m.body(ba).name, f"{other} arm {self.m.body(self.m.geom_bodyid[b]).name}")
                elif b in self.tile_geom and self.tile_geom[b] not in ignore_tiles:
                    pair = (self.m.body(ba).name, self.tile_names[self.tile_geom[b]])
                else:
                    continue
                out.append(pair)
                deep[pair] = max(deep.get(pair, 0.0), -c.dist)
        return deep if depths else out

    def jaw_gap_mm(self, arm, grip_raw):
        t = self.truth[arm]
        q = t.q(self.raw[arm])
        f, m = t.jaw_tips(q, grip_raw)
        return float(np.linalg.norm((m - f)[:2]) * 1000), f, m

    def advance(self, seconds):
        """Robot time passes: keep video frames at video_dt."""
        self.clock += seconds
        while self._next_frame <= self.clock:
            self.frames.append(self.video_frame())
            self._next_frame += self.video_dt

    # Rendering -------------------------------------------------------------------------------------
    def _renderer(self, key, w, h):
        import threading
        key = (threading.get_ident(), key)   # an EGL context belongs to the thread that made it
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.m, h, w)
        return self._renderers[key]

    def render(self, which):
        """BGR frame as the real camera would deliver it. which: 'overhead', 'right' or 'left' (wrist)."""
        lens = self.lenses[which]
        if which == "overhead":
            cam = "overhead"
        else:
            t = self.truth[which]
            R, p = t.camera(t.q(self.raw[which]))
            self.d.mocap_pos[self.cam_mocap[which]] = p
            self.d.mocap_quat[self.cam_mocap[which]] = mj_quat_from_cv(R)
            mujoco.mj_forward(self.m, self.d)
            cam = f"{which}_wrist"
        r = self._renderer(which, *lens.canvas)
        r.update_scene(self.d, camera=cam, scene_option=self.show_all if which == "overhead" else None)
        img = lens.apply(r.render())
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def render_side(self, w=960, h=540):
        r = self._renderer("side", w, h)
        r.update_scene(self.d, camera="side", scene_option=self.show_all)
        return cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)

    def video_frame(self):
        ov = cv2.resize(self.render("overhead"), (960, 540))
        side = self.render_side()
        wr = [cv2.resize(self.render(a), (480, 270)) for a in ("left", "right") if a in self.arms]
        while len(wr) < 2:
            wr.append(np.zeros((270, 480, 3), np.uint8))
        right_col = np.vstack(wr)
        top = np.hstack([ov, side])
        bottom = np.hstack([right_col[:270], right_col[270:], np.zeros((270, 960, 3), np.uint8)])
        frame = np.vstack([top, bottom])
        y = 560
        for line in self.notes[-9:]:
            cv2.putText(frame, line[:110], (980, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24
        cv2.putText(frame, f"robot time {self.clock:6.1f} s (real speed limits)", (980, 1070),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        for txt, x0, y0 in (("overhead D435i (YOLO input)", 8, 22), ("side view (not a robot camera)", 968, 22),
                            ("left wrist", 8, 562), ("right wrist", 488, 562)):
            cv2.putText(frame, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        return frame

    def note(self, text):
        self.notes.append(text)
        print(f"[sim {self.clock:6.1f}s] {text}", flush=True)

    def write_video(self, path, fps=12):
        if not self.frames:
            return None
        path = Path(path)
        tmp = path.with_suffix(".raw.mp4")
        h, w = self.frames[0].shape[:2]
        vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in self.frames:
            vw.write(f)
        vw.release()
        import subprocess
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "26", str(path)])
        if r.returncode == 0:
            tmp.unlink()
            return path
        tmp.rename(path)
        return path


# Simulated arm server ------------------------------------------------------------------------------
ACTIVE = None   # the ConnectedSim SimArmClient talks to (set by the driver)


# Steady servo error of the real arms with the arm stretched out (2026-12-16 left hu runs, right default runs): lift,
# elbow and wrist flex stop this many counts past the goal (all three lower the jaw tips, about 5 mm in total), the
# base stops this many counts short of a turn. ConnectedSim.sag = SAG_RAW turns it on for both arms.
SAG_RAW = {"shoulder_lift": 7, "elbow_flex": 6, "wrist_flex": 5, "shoulder_pan": 4}
SAG_BELOW_MM = 80.0       # ... for goals with the jaw tips this low (pushes and travel at 60 mm; folded rest 110)


class SimStop(Exception):
    pass


# Simulation only (2026-12-17): {arm: {joint: (lo, hi)}} on top of motion.json, to compare a proposed range before it
# is approved. Never read by the real arm code.
RANGE_OVERRIDE = {}


class SimArmClient:
    """grasp_tile.ArmClient stand-in: same call() replies as so101_workspace/scripts/arm_server.py."""

    def __init__(self, log, arm="left"):
        if ACTIVE is None:
            raise RuntimeError("connected_sim.ACTIVE is not set")
        self.sim, self.arm, self.log = ACTIVE, arm, log
        self.cfg = self.sim.motion[arm]
        self.ranges = self.cfg["validated_ranges_raw"]
        self.holding = False
        self.stopped = False
        self.n = 0
        self.pan_err, self.pan_goal = 0, None
        st = self.cfg.get("streaming") or {}
        self.hello = dict(ok=True, ready=True, pos=dict(self.sim.raw[arm]), grasp=self.cfg["grasp"],
                          ranges={k: list(v) for k, v in self.ranges.items()},
                          streaming=st if st.get("approved") is True else None, servo_gains={})

    # protocol
    def call(self, cmd, **kw):
        self.n += 1
        msg = dict(id=self.n, cmd=cmd, **kw)
        try:
            r = getattr(self, "_" + cmd)(**kw)
            r = r if "ok" in r else dict(ok=True, **r)
        except SimStop as exc:
            r = dict(ok=False, stop=True, reason=str(exc), pos=dict(self.sim.raw[self.arm]))
        except (ValueError, KeyError) as exc:
            r = dict(ok=False, error=str(exc), pos=dict(self.sim.raw[self.arm]))
        self.log({"call": msg, "reply": r, "sim_clock": round(self.sim.clock, 2)})
        return r

    def stop(self):
        self.stopped = True

    def close(self):
        pass

    # commands
    def _enable(self):
        self.holding = True
        return dict(pos=dict(self.sim.raw[self.arm]))

    def _positions(self):
        return dict(pos=dict(self.sim.raw[self.arm]))

    def _temps(self):
        return dict(temps={j: 33 for j in (*ARM, "gripper")})

    def _release(self):
        # torque off: the gripper goes limp and a held tile falls
        for i, rel in self.sim.held[self.arm]:
            what = self.sim.hinge_release(i, rel) if isinstance(rel, dict) else sim_drop(self.sim, i, self.arm)
            self.sim.note(f"{self.arm}: torque off, {self.sim.tile_names[i]} fell ({what})")
        self.sim.held[self.arm] = []
        self.holding = False
        return dict(released=True, recorded=None)

    def _stop(self):
        return dict(pos=dict(self.sim.raw[self.arm]))

    _freeze = _stop

    def _move(self, goal, speed=None, contact=None, settle=True, gripper=None):
        if not self.holding:
            raise SimStop("move before enable")
        if self.stopped:
            raise SimStop("stopped")
        sim, arm = self.sim, self.arm
        goal = {j: int(goal[j]) for j in ARM}
        for j in ARM:
            lo, hi = self.ranges[j]
            if not lo <= goal[j] <= hi:
                raise ValueError(f"{j} goal {goal[j]} outside validated range [{lo}, {hi}]")
        if gripper is not None and contact:
            raise ValueError("gripper motion during a contact-checked move is not allowed")
        g_reply = None
        if gripper is not None and int(gripper) >= sim.raw[arm]["gripper"]:
            g_reply = self._gripper(int(gripper))      # opening: the real server starts it with the arm motion
        start = {j: sim.raw[arm][j] for j in ARM}
        dest = dict(goal)
        sag = getattr(sim, "sag", None)
        if sag and sim.belief[arm].tip(sim.belief[arm].q(goal))[2] * 1000 > SAG_BELOW_MM:
            sag = None              # measured with the arm stretched low over the table only, not folded
        if sag:
            for j, v in sag.items():
                if j != "shoulder_pan":
                    dest[j] = goal[j] + v
            if self.pan_goal is not None and abs(goal["shoulder_pan"] - self.pan_goal) >= 2:
                self.pan_err = -int(np.sign(goal["shoulder_pan"] - self.pan_goal)) * sag.get("shoulder_pan", 0)
            self.pan_goal = goal["shoulder_pan"]
            dest["shoulder_pan"] = goal["shoulder_pan"] + self.pan_err
        dist = max(abs(goal[j] - start[j]) for j in ARM)
        mj = self.cfg["multi_joint"]
        if dist > mj["max_move_raw"]:
            raise ValueError(f"move of {dist} counts exceeds max_move_raw {mj['max_move_raw']}")
        v = min(float(speed or mj["max_speed_raw_per_s"]), mj["max_speed_raw_per_s"])
        n = max(1, int(np.ceil(dist / 2)))
        held = {i for i, _ in sim.held[arm]}
        # Contacts the arm already has when the move starts (e.g. rising after a contact stop) only count
        # if they get deeper; a real arm moving away from a touch is free.
        before = sim.touching(arm, ignore_tiles=held, depths=True)
        for k in range(1, n + 1):
            prev = dict(sim.raw[arm])
            for j in ARM:
                sim.raw[arm][j] = int(round(start[j] + (dest[j] - start[j]) * k / n))
            sim.apply()
            sim.resolve_pushes()
            sim.advance(dist / v / n)
            now = sim.touching(arm, ignore_tiles=held, depths=True)
            hits = [p for p, dd in now.items() if dd > before.get(p, 0.0) + CONTACT_DEPTH_M]
            for p in list(before):            # remember the shallowest depth reached, so pushing back in counts
                before[p] = min(before[p], now.get(p, 0.0))
            if hits:
                if hits[0][1] != "table":
                    sim.disturbed.append(dict(t=round(sim.clock, 1), arm=arm, tile=hits[0][1], by=hits[0][0], when="move"))
                if contact:
                    sim.note(f"{arm}: contact {hits[0][0]} with {hits[0][1]}")
                    return dict(ok=False, contact=True, reason=f"contact: {hits[0][0]} touched {hits[0][1]}",
                                pos=dict(sim.raw[arm]))
                sim.raw[arm] = prev
                sim.apply()
                sim.note(f"{arm}: COLLISION {hits[0][0]} with {hits[0][1]} (no contact check on this move)")
                raise SimStop(f"sim collision: {hits[0][0]} hit {hits[0][1]}")
        if gripper is not None and g_reply is None:
            g_reply = self._gripper(int(gripper))      # closing: done by the time the arm arrives
        out = dict(pos=dict(sim.raw[arm]))
        if g_reply is not None:
            out["gripper"] = {k: v for k, v in g_reply.items() if k != "ok"}
        return out

    def _traj(self, dt, points, label=None, settle=True, log_dir=None, contact=None, slow_from=None):
        """Timed trajectory (arm_server traj): the points are followed in order, same contact rule as move."""
        if not self.holding:
            raise SimStop("traj before enable")
        if not self.hello["streaming"]:
            raise ValueError("ValueError: streaming motion is not approved")
        sim, arm = self.sim, self.arm
        held = {i for i, _ in sim.held[arm]}
        before = sim.touching(arm, ignore_tiles=held, depths=True)
        g_last = None
        for pt in points:
            prev = dict(sim.raw[arm])
            for j in ARM:
                v = int(round(pt["q"][j]))
                lo, hi = self.ranges[j]
                if not lo <= v <= hi:
                    raise ValueError(f"ValueError: {j} {v} outside validated range [{lo}, {hi}]")
                sim.raw[arm][j] = v
            sim.apply()
            sim.resolve_pushes()
            sim.advance(dt)
            held = {i for i, _ in sim.held[arm]}
            now = sim.touching(arm, ignore_tiles=held, depths=True)
            hits = [p for p, dd in now.items() if dd > before.get(p, 0.0) + CONTACT_DEPTH_M]
            for p in list(before):
                before[p] = min(before[p], now.get(p, 0.0))
            if hits:
                if hits[0][1] != "table":
                    sim.disturbed.append(dict(t=round(sim.clock, 1), arm=arm, tile=hits[0][1], by=hits[0][0], when=label))
                if contact:
                    sim.note(f"{arm}: contact {hits[0][0]} with {hits[0][1]} during {label}")
                    return dict(ok=False, contact=True, reason=f"contact: {hits[0][0]} touched {hits[0][1]}",
                                pos=dict(sim.raw[arm]))
                sim.raw[arm] = prev
                sim.apply()
                sim.note(f"{arm}: COLLISION {hits[0][0]} with {hits[0][1]} during {label}")
                raise SimStop(f"sim collision: {hits[0][0]} hit {hits[0][1]}")
            if "g" in pt and pt["g"] != g_last:
                g_last = int(pt["g"])
                if g_last != sim.raw[arm]["gripper"]:
                    self._gripper(g_last)
        out = dict(pos=dict(sim.raw[arm]))
        if g_last is not None:
            out["gripper"] = dict(pos=sim.raw[arm]["gripper"])
        return out

    def _gripper(self, goal, torque_limit=None):
        out = self._gripper_core(goal, torque_limit)
        sim, arm = self.sim, self.arm
        held = {i for i, _ in sim.held[arm]}
        for body, other in sim.touching(arm, ignore_tiles=held):
            if other != "table":
                sim.disturbed.append(dict(t=round(sim.clock, 1), arm=arm, tile=other, by=body, when="gripper"))
                sim.note(f"{arm}: DISTURBED {other}: {body} pressed into it while the gripper moved")
        return out

    def _gripper_core(self, goal, torque_limit=None):
        if not self.holding:
            raise SimStop("gripper command before enable")
        sim, arm = self.sim, self.arm
        lo, hi = self.ranges["gripper"]
        goal = int(np.clip(goal, lo, hi))
        cur = sim.raw[arm]["gripper"]
        out = {} if torque_limit is None else {"torque_limit": int(torque_limit)}
        speed = self.cfg["grasp"]["gripper_speed_raw"]
        if goal >= cur:
            if sim.held[arm]:
                for i, rel in sim.held[arm]:
                    drop = sim.hinge_release(i, rel) if isinstance(rel, dict) else sim_drop(sim, i, arm)
                    sim.note(f"{arm}: released {sim.tile_names[i]} ({drop})")
                sim.held[arm] = []
            sim.raw[arm]["gripper"] = goal
            sim.apply()
            sim.advance(abs(goal - cur) / speed)
            return dict(out, pos=goal, goal=goal, reached=True, stalled=False)
        if sim.held[arm]:   # squeezing a held tile further: stays at contact
            return dict(out, pos=cur, goal=goal, reached=False, stalled=True)
        grab = grasp_candidates(sim, arm)
        if not grab:
            sim.raw[arm]["gripper"] = goal
            sim.apply()
            sim.advance(abs(goal - cur) / speed)
            return dict(out, pos=goal, goal=goal, reached=True, stalled=False)
        width = max(g["extent_mm"] for g in grab) + 2 * JAW_PAD_MM[arm]
        a, b = goal, cur     # gap(a) < width <= gap(b)
        for _ in range(20):
            mid = (a + b) // 2
            if sim.jaw_gap_mm(arm, mid)[0] < width:
                a = mid
            else:
                b = mid
            if b - a <= 1:
                break
        if sim.jaw_gap_mm(arm, b)[0] < width:   # the jaws were already closer than the tile: no pinch
            sim.raw[arm]["gripper"] = goal
            sim.apply()
            return dict(out, pos=goal, goal=goal, reached=True, stalled=False)
        sim.raw[arm]["gripper"] = b
        sim.apply()
        gap, f, m = sim.jaw_gap_mm(arm, b)
        u = (m - f)[:2] / np.linalg.norm((m - f)[:2])
        G = sim.gripper_T(arm)
        held = []
        for g in grab:
            p, R = sim.tile_pose(g["i"])
            # the moving jaw pushes the tile against the fixed jaw (its pad or ball)
            slide = (JAW_PAD_MM[arm] + g["extent_mm"] / 2 - g["s_mm"]) / 1000
            p = p + np.r_[u * slide, 0]
            sim.set_tile(g["i"], p, R)
            hinge = hinge_grip(sim, arm, g["i"], p, R)
            if hinge is not None:
                held.append((g["i"], hinge))
                sim.note(f"{arm}: pinched the end of {sim.tile_names[g['i']]} (hinge on its far edge, slid {slide * 1000:+.1f} mm)")
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
            held.append((g["i"], np.linalg.inv(G) @ T))
            sim.note(f"{arm}: gripped {sim.tile_names[g['i']]} (slid {slide * 1000:+.1f} mm onto the fixed jaw)")
        sim.held[arm] = held
        sim.apply()
        sim.advance(abs(b - cur) / speed)
        return dict(out, pos=b, goal=goal, reached=False, stalled=True)


def hinge_grip(sim, arm, i, p, R):
    """Hinge parameters when the pinch is at one end of a flat tile (the flip), else None."""
    if abs(R[2, 2]) < 0.7 or p[2] > 0.009:   # only a flat tile on the table
        return None
    mid = sim.jaw_mid(arm)
    a = R[:, 1] / np.linalg.norm(R[:, 1])
    s_long = float((mid - p) @ a) * 1000
    if abs(s_long) < TILE_MM[1] / 2 - HINGE_END_MM:
        return None
    e = -np.sign(s_long)
    H = p + e * a * TILE_MM[1] / 2000 - np.array([0, 0, TILE_MM[2] / 2000])
    d = -e * a
    d[2] = 0
    d /= np.linalg.norm(d)
    n = np.cross(d, [0, 0, 1.0])
    v = mid - H
    return dict(H=H, d=d, n=n, p0=p.copy(), R0=R.copy(), a_u=float(v @ d), a_z=float(v[2]), a_w=float(v @ n), theta=0.0)


def grasp_candidates(sim, arm):
    """Tiles the closing jaws would pinch: between the tips along the closing line, overlapping the pads."""
    q = sim.truth[arm].q(sim.raw[arm])
    f, m = sim.truth[arm].jaw_tips(q, sim.raw[arm]["gripper"])
    f, m = f * 1000, m * 1000
    gap = np.linalg.norm((m - f)[:2])
    u = (m - f)[:2] / gap
    w = np.array([-u[1], u[0]])
    tip_z = min(f[2], m[2])
    out = []
    for i in range(len(sim.tile_names)):
        p, R = sim.tile_pose(i)
        p = p * 1000
        half = TILE_MM / 2
        ext = np.abs(R) @ half           # world half extents of the box (axis aligned bound for a rotated box)
        ext_u = float(np.abs(R[:2, :].T @ u) @ half * 2)
        ext_w = float(np.abs(R[:2, :].T @ w) @ half * 2)
        bottom, top = p[2] - ext[2], p[2] + ext[2]
        if not (bottom - 1 < tip_z + 12 and tip_z < top - 2):    # pads span about 12 mm up from the tips
            continue
        d = p[:2] - f[:2]
        s, lat = float(d @ u), float(d @ w)
        pad = JAW_PAD_MM[arm]
        if abs(lat) > ext_w / 2 - 3 or s - ext_u / 2 < pad - 2 or s + ext_u / 2 > gap - pad + 2:
            continue
        out.append(dict(i=i, extent_mm=ext_u, s_mm=s, lateral_mm=lat))
    return out


def support_top_mm(sim, i, xy):
    top = 0.0
    for k in range(len(sim.tile_names)):
        if k == i or any(k == h for arm in sim.arms for h, _ in sim.held[arm]):
            continue
        p, R = sim.tile_pose(k)
        if np.linalg.norm(p[:2] * 1000 - xy) < 18:
            top = max(top, p[2] * 1000 + (np.abs(R) @ (TILE_MM / 2))[2])
    return top


def sim_drop(sim, i, arm):
    """The released tile lands flat (face up or down as held) on what is under it."""
    p, R = sim.tile_pose(i)
    z_axis = R[:, 2]
    xy = p[:2] * 1000
    under = support_top_mm(sim, i, xy)
    bottom = p[2] * 1000 - (np.abs(R) @ (TILE_MM / 2))[2]
    if abs(R[2, 1]) > 0.7:   # long axis vertical: set down standing on its end
        sgn = np.sign(R[2, 1])
        zl = R[:, 2].copy()
        zl[2] = 0
        zl /= np.linalg.norm(zl)
        yl = np.array([0, 0, sgn])
        R2, z = np.column_stack([np.cross(yl, zl), yl, zl]), under + TILE_MM[1] / 2
        sim.set_tile(i, np.r_[xy, z] / 1000, R2)
        return f"set down standing, fell {bottom - under:.1f} mm"
    if abs(z_axis[2]) > 0.7:
        yaw = np.arctan2(R[1, 1], R[0, 1])
        Rz = Rotation.from_euler("z", yaw - np.pi / 2).as_matrix()
        R2 = Rz if z_axis[2] > 0 else Rz @ Rotation.from_euler("y", np.pi).as_matrix()
        z = under + 7.0
    else:
        R2, z = R, under + (np.abs(R) @ (TILE_MM / 2))[2]
    sim.set_tile(i, np.r_[xy, z] / 1000, R2)
    return f"fell {bottom - under:.1f} mm onto {'the table' if under == 0 else 'a tile'}"


# Feeds ---------------------------------------------------------------------------------------------
class SimFeed:
    """camera_feeds.Feed stand-in: every read renders the current simulator state."""

    def __init__(self, sim, which):
        import threading
        import time
        self.sim, self.which, self.name = sim, which, which
        self.error = None
        self.ready = threading.Event()
        self.ready.set()
        self._time = time.monotonic
        self.frame, self.t = None, 0.0

    def get(self):
        self.frame, self.t = self.sim.render(self.which), self._time()
        return self.frame.copy(), self.t

    def recent(self):
        f, t = self.get()
        return ((f, t),)

    def wait_newer(self, after, timeout=5.0):
        f, t = self.get()
        while t <= after:
            f, t = self.get()
        return f

    def stop(self):
        pass


def set_active(sim):
    global ACTIVE
    ACTIVE = sim
    isolate_hardware(sim.out / "runs")


def isolate_hardware(runs):
    """Make sure nothing in this process can reach a real arm (2026-12-15 incident: flip_tile imports grasp_tile
    as `grasp_tile`, a second module copy, so patching `scripts.grasp_tile.ArmClient` alone left the real
    ArmClient in use and a sim run started the real left arm_server; it got no command before the run stopped).

    1. Any subprocess whose command line mentions arm_server (or another motion script) is refused.
    2. Every loaded copy of grasp_tile gets SimArmClient and the sim run folder, now and on later import."""
    import builtins
    import subprocess
    import sys as _sys

    runs = Path(runs)
    runs.mkdir(parents=True, exist_ok=True)
    if not getattr(subprocess.Popen, "_sim_guard", False):
        real_popen = subprocess.Popen
        banned = ("arm_server", "move_pose", "stream_motion", "jog_panel", "manual_joint_control", "lerobot")

        class GuardedPopen(real_popen):
            _sim_guard = True

            def __init__(self, args, *a, **kw):
                text = " ".join(map(str, args)) if isinstance(args, (list, tuple)) else str(args)
                if any(b in text for b in banned):
                    raise RuntimeError(f"simulation: refused to start a real robot process: {text}")
                super().__init__(args, *a, **kw)

        subprocess.Popen = GuardedPopen

    def patch(mod):
        mod.ArmClient = SimArmClient
        mod.runs_dir = lambda: runs

    for name in ("grasp_tile", "scripts.grasp_tile"):
        if name in _sys.modules:
            patch(_sys.modules[name])
    if not getattr(builtins.__import__, "_sim_guard", False):
        real_import = builtins.__import__

        def guarded_import(name, *a, **kw):
            mod = real_import(name, *a, **kw)
            for n in ("grasp_tile", "scripts.grasp_tile"):
                m = _sys.modules.get(n)
                if m is not None and getattr(m, "ArmClient", None) is not SimArmClient:
                    patch(m)
            return mod

        guarded_import._sim_guard = True
        builtins.__import__ = guarded_import


def check_sheet(sim, tol_px=2.0):
    """Gate: printed cell corners land where the real overhead survey projects them (texture orientation,
    camera pose and lens all right). Returns the median and worst error in pixels."""
    img = sim.render("overhead")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = sim.overhead_survey
    errs = []
    for k in ("W01", "W12", "W13", "W28", "W29", "W40", "H09", "B", "T", "DH01", "M11"):
        c = CELLS[k]
        hx, hy = c["depth"] / 2, c["width"] / 2
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = s.project([[c["xy"][0] + sx * hx, c["xy"][1] + sy * hy, 0.0]]).reshape(2)
            u, v = int(round(p[0])), int(round(p[1]))
            if not (8 <= u < 1272 and 8 <= v < 712):
                continue
            win = gray[v - 8:v + 9, u - 8:u + 9].astype(float)
            dark = win < np.percentile(gray, 10) + 25
            if dark.sum() < 5:
                errs.append(99.0)
                continue
            yy, xx = np.nonzero(dark)
            errs.append(float(np.min(np.hypot(xx - 8, yy - 8))))
    errs = np.array(errs)
    return float(np.median(errs)), float(errs.max()), img


def operate(job, answer, timeout_s=1800):
    """Scripted operator: runs the job thread and answers each prompt with answer(prompt, keys) -> key or None.
    Every answer is logged in the job's events, so the run shows exactly what the 'operator' pressed."""
    import time
    job.start()
    seen = None
    t0 = time.time()
    while not job.finished:
        if time.time() - t0 > timeout_s:
            job.request_stop()
            raise TimeoutError("scripted operator: job did not finish")
        p, keys, started = job.prompt, tuple(job.prompt_keys or ()), job.gate_started
        token = (p, keys, started)
        if p and keys and token != seen:
            k = answer(p, keys)
            if k:
                seen = token
                job.log({"sim_operator": k, "prompt": p[:160]})
                job.keys.put(k)
        time.sleep(0.02)
    job.join(timeout=30)
