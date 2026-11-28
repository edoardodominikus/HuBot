"""Render HuBot training images in the SO101-ARM MuJoCo rig, with YOLO labels taken from the simulator.

The rig (LACK table, both SO-101 arms, clamps, D435i on its tripod) comes from SO101-ARM. Its schematic
tile faces are replaced by our 42 scans (tiles_raw/). Every frame re-randomises:
  * tile layout: robot hand row (upright or face up), discard rows of all four seats, scattered tiles,
    face-down walls, opponents' upright hands (face hidden), and some empty tables (negatives)
  * which face each tile shows, tile/back/table/floor colours, lights, both arm poses (occlusion)
  * camera: around the nominal D435i pose, or a free view of the table (for webcam tests)
Labels are the image bbox of each tile FACE (same convention as make_synth.py), kept only when at least
half the face is visible in the segmentation render and the box is not cut by the image border.

Needs Linux + this repository's simulation environment (bash scripts/setup.sh at the repo root).
From projects/vision on a headless GPU machine:

    MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --preview 12
    MUJOCO_GL=egl ../../.venv/bin/python tools/make_sim.py --train 3000 --val 300

--preview writes data/sim_preview/*.jpg with the labels drawn; check them before generating everything.
Files are named sim_*, so make_synth.py (which only deletes synth_*) leaves them alone.
"""
import argparse, glob, os, sys, zlib
from pathlib import Path

import cv2
import numpy as np

CLASSES = [f'{i}{s}' for s in 'mps' for i in range(1, 10)] + [f'{i}z' for i in range(1, 8)] + [f'{i}f' for i in range(1, 9)]
N_TILES = 126                       # bodies in the scene; unused ones are parked below the floor
W, H = 1280, 720                    # MuJoCo offscreen buffer in SO101-ARM is 1280x960, so this fits
HIDDEN_Z = -3.0


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


UPRIGHT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0.0]])     # SO101-ARM's hand pose: face toward -x, top up
FACE_DOWN = np.diag([1.0, -1, -1])                             # rotate 180 deg about x


def look_at(pos, target):
    """Camera rotation matrix (columns = camera x, y, z axes; MuJoCo cameras look along -z)."""
    back = np.asarray(pos, float) - target
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return np.column_stack([right, up, back])


class Layout:
    """Places tile groups on the table without overlaps. Each tile is (rotation 3x3, centre xyz)."""

    def __init__(self, rng, size, half_table, blocked):
        self.rng, self.size, self.half = rng, size, half_table
        self.disks = list(blocked)        # (x, y, r) already occupied
        self.tiles = []

    def radius(self, kind):
        w, l, h = self.size
        return 0.5 * np.hypot(w, h if kind == 'upright' else l)

    def add_row(self, n, start, direction, kind, angle, gap, levels=1):
        """n tiles along `direction` (radians). angle = yaw for flat tiles, facing yaw for upright."""
        w, l, h = self.size
        d = np.array([np.cos(direction), np.sin(direction)])
        if kind == 'up':
            R = rot_z(angle)
        elif kind == 'down':
            R = rot_z(angle) @ FACE_DOWN
        else:
            R = rot_z(angle) @ UPRIGHT
        r = self.radius(kind)
        new = []
        for j in range(n):
            xy = np.asarray(start) + d * j * (w + gap)
            if np.any(np.abs(xy) > self.half - r):
                return False
            if any(np.hypot(*(xy - (x, y))) < r + rr + 0.002 for x, y, rr in self.disks):
                return False
            for lev in range(levels):
                z = (l / 2 if kind == 'upright' else h / 2 + lev * h) + 0.0002
                new.append((R, np.array([xy[0], xy[1], z])))
        self.disks += [(c[0], c[1], r) for _, c in new]
        self.tiles += new
        return True

    def try_add(self, tries, fn):
        for _ in range(tries):
            if fn():
                return True
        return False


def make_layout(rng, size, half, blocked):
    L = Layout(rng, size, half, blocked)
    if rng.random() < 0.08:
        return L.tiles                                      # empty table: negatives (arms, clamps, tripod)
    w, l, h = size
    u = rng.uniform
    seat = lambda: rng.integers(4) * np.pi / 2              # which player's side a group belongs to

    # robot's own hand, near the robot edge (-x), facing the camera
    if rng.random() < 0.8:
        n = int(rng.integers(6, 18))
        kind = 'upright' if rng.random() < 0.7 else 'up'
        jit = np.deg2rad(u(-6, 6))
        if kind == 'upright':                               # facing yaw 0 = face toward -x; row runs along -y
            L.try_add(20, lambda: L.add_row(n, (u(-0.22, -0.13), u(0.0, 0.2)), -np.pi / 2 + jit, kind, jit, u(0, 0.0015)))
        else:                                               # face up, readable from -x: yaw -90 deg; row along +... -y
            L.try_add(20, lambda: L.add_row(n, (u(-0.22, -0.13), u(0.0, 0.2)), -np.pi / 2 + jit, kind, -np.pi / 2 + jit, u(0, 0.0015)))

    # discard / meld rows of all four seats (rotated 0/90/180/270 as seen by the camera)
    for _ in range(int(rng.integers(0, 6))):
        s, jit = seat(), np.deg2rad(u(-8, 8))
        yaw = -np.pi / 2 + s + jit
        n, rows, gap = int(rng.integers(2, 7)), int(rng.integers(1, 4)), u(0.0003, 0.004)
        def group():
            start = np.array([u(-0.2, 0.2), u(-0.2, 0.2)])
            ok = True
            for r_ in range(rows):                          # next row one tile length further "up" the tile
                off = r_ * (l + u(0.001, 0.006)) * np.array([np.cos(yaw + np.pi / 2), np.sin(yaw + np.pi / 2)])
                ok = L.add_row(n, start + off, yaw, 'up', yaw, gap) and ok
            return ok
        L.try_add(10, group)

    # scattered single tiles, any yaw
    for _ in range(int(rng.integers(0, 14))):
        L.try_add(10, lambda: L.add_row(1, (u(-0.23, 0.23), u(-0.23, 0.23)), 0, 'up', u(-np.pi, np.pi), 0))

    # face-down walls, one or two levels (no label: the face is hidden)
    for _ in range(int(rng.integers(0, 4))):
        yaw = seat() + np.deg2rad(u(-3, 3))
        n, lev = int(rng.integers(4, 13)), int(rng.integers(1, 3))
        L.try_add(10, lambda: L.add_row(n, (u(-0.2, 0.2), u(-0.2, 0.2)), yaw, 'down', yaw, 0.0005, lev))

    # opponents' upright hands, seen from the back or edge-on (labelled automatically if a face shows)
    for _ in range(int(rng.integers(0, 3))):
        face = rng.choice([np.pi / 2, np.pi, -np.pi / 2]) + np.deg2rad(u(-8, 8))
        n = int(rng.integers(5, 14))
        L.try_add(10, lambda: L.add_row(n, (u(-0.2, 0.22), u(-0.2, 0.2)), face - np.pi / 2, 'upright', face, u(0, 0.0015)))
    return L.tiles[:N_TILES]


def photometric(rng, img):
    f = img.astype(np.float32) * rng.uniform(0.7, 1.2) + rng.uniform(-20, 20)
    f *= rng.uniform(0.94, 1.06, 3)
    if rng.random() < 0.4:
        g = cv2.resize(rng.uniform(0.7, 1.1, (2, 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        f *= g[..., None]
    f = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        f = cv2.GaussianBlur(f, (3, 3) if rng.random() < 0.7 else (5, 5), 0)
    if rng.random() < 0.25:
        d = rng.uniform(0.45, 0.8)
        f = cv2.resize(cv2.resize(f, None, fx=d, fy=d, interpolation=cv2.INTER_AREA), (W, H))
    f = np.clip(f.astype(np.float32) + rng.normal(0, rng.uniform(1, 7), f.shape), 0, 255).astype(np.uint8)
    return f, int(rng.integers(65, 95))


def worker(job):
    so101, tiles_dir, out, split, indices, preview = job
    sys.path[:0] = [str(so101 / 'src'), str(so101)]
    import mujoco, yaml
    from demos.lack_d435i import configure_rig
    from demos.lack_upright_grip import trial_scene
    from xlerobot_mahjong.perception import CameraCalibration

    rig = yaml.safe_load((so101 / 'configs/lack_d435i.yaml').read_text())
    identities = (CLASSES * 3)[:N_TILES]                    # every class present, so every face material exists

    def configure(cfg):
        configure_rig(cfg, rig)
        tz = cfg['tile_size'][2] / 2 - cfg['table_height'] + 0.0002
        cfg.update(count=N_TILES, mahjong_faces=True, tile_identities=identities, player_placements=[],
                   tile_photo_dir=str(tiles_dir),           # absolute path: our scans replace the schematic faces
                   tile_poses=[[0.6 + 0.04 * (i % 12), -0.5 + 0.045 * (i // 12), tz, 1, 0, 0, 0] for i in range(N_TILES)])

    scene, arms, _ = trial_scene(rig['hand_row_inward_cm'], 0, dual=True, configure=configure,
                                 near_wall_shift_cm=rig['near_wall_shift_cm'], right_wall_shift_cm=rig['right_wall_shift_cm'])
    m, d = scene.model, scene.data
    cfg = scene.config
    size = np.array(cfg['tile_size'])
    half_table = cfg['table_size'][0] / 2
    qpos0 = d.qpos.copy()
    cam = m.camera('rgbd').id
    nominal_pos, nominal_aim, nominal_fov = np.array(rig['rgb_position_m']), np.array(rig['aim_m']), rig['rgb']['vertical_fov_deg']
    faces = np.array([m.geom(f'tile_{i}_face').id for i in range(N_TILES)])
    bodies = [m.geom(f'tile_{i}_collision').id for i in range(N_TILES)]
    backs = [m.geom(f'tile_{i}_back').id for i in range(N_TILES)]
    mat = {c: m.mat(f'face_{c}').id for c in CLASSES}
    table = [m.geom('table').id] + [g for g in range(m.ngeom) if (m.geom(g).name or '').startswith('table_leg')]
    floor = m.geom('floor').id
    tile_bodies = {m.body(f'tile_{i}').id for i in range(N_TILES)}
    arm_geoms, bases = {}, []
    for side, arm in arms.items():
        base = m.body(side + '_base').id
        bases.append(d.xpos[base][:2].copy())
        def under(b):
            while b > 0:
                if b == base:
                    return True
                b = m.body_parentid[b]
            return False
        arm_geoms[side] = [g for g in range(m.ngeom) if under(m.geom_bodyid[g])]
    light0 = m.light_diffuse.copy()
    renderer = mujoco.Renderer(m, height=H, width=W)
    w, l, h = size
    local_face = np.array([[x * w * 0.49, y * l * 0.49, h / 2 + 0.0001] for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])

    for idx in indices:
        rng = np.random.default_rng([zlib.crc32(split.encode()), idx, 7])
        d.qpos[:] = qpos0
        d.qvel[:] = 0

        # --- arms: random pose around the parked one, rejected if it reaches into the table
        for side, arm in arms.items():
            park = qpos0[arm.qadr]
            for _ in range(8):
                q = park + rng.uniform(-1, 1, len(park)) * np.array([1.0, 0.7, 0.7, 0.8, 1.5, 0.6])[:len(park)]
                q = np.clip(q, arm.limits[:, 0], arm.limits[:, 1])
                d.qpos[arm.qadr] = q
                mujoco.mj_kinematics(m, d)
                if d.geom_xpos[arm_geoms[side], 2].min() > 0.01:
                    break
            else:
                d.qpos[arm.qadr] = park
        mujoco.mj_kinematics(m, d)
        arm_low = [np.r_[d.geom_xpos[g, :2], 0.03] for s in arm_geoms for g in arm_geoms[s] if d.geom_xpos[g, 2] < 0.08]

        # --- tiles
        blocked = [(x, y, 0.07) for x, y in bases] + [tuple(p) for p in arm_low]
        placed = make_layout(rng, size, half_table, blocked)
        cls = rng.integers(0, len(CLASSES), N_TILES)
        for i in range(N_TILES):
            j = m.joint(f'tile_{i}_free')
            a = j.qposadr[0]
            if i < len(placed):
                Rm, c = placed[i]
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, Rm.flatten())
                d.qpos[a:a + 7] = np.r_[c, q]
            else:
                d.qpos[a:a + 7] = [0, 0, HIDDEN_Z - 0.05 * i, 1, 0, 0, 0]
            m.geom_matid[faces[i]] = mat[CLASSES[cls[i]]]

        # --- colours and lights
        ivory = np.clip(np.array([0.96, 0.95, 0.9]) * rng.uniform(0.85, 1.05) + rng.uniform(-0.03, 0.03, 3), 0, 1)
        back = rng.choice([[0.2, 0.5, 0.3], [0.15, 0.3, 0.6], [0.85, 0.65, 0.2], [0.4, 0.46, 0.34], [0.8, 0.4, 0.15]])
        back = np.clip(np.array(back) + rng.uniform(-0.06, 0.06, 3), 0, 1)
        for g in bodies:
            m.geom_rgba[g, :3] = ivory
        for g in backs:
            m.geom_rgba[g, :3] = back
        tab = rng.choice([[0.94, 0.94, 0.93], [0.74, 0.58, 0.42], [0.2, 0.42, 0.3], [0.5, 0.5, 0.5], [0.22, 0.22, 0.24], [0.3, 0.38, 0.55]])
        tab = np.clip(np.array(tab) * rng.uniform(0.85, 1.1) + rng.uniform(-0.04, 0.04, 3), 0, 1)
        for g in table:
            m.geom_rgba[g, :3] = tab
        m.geom_rgba[floor, :3] = rng.uniform(0.15, 0.7, 3)
        tint = rng.uniform(0.9, 1.1, 3)
        m.light_diffuse[:] = np.clip(light0 * rng.uniform(0.5, 1.2) * tint, 0, 1)
        m.vis.headlight.ambient[:] = rng.uniform(0.05, 0.4)
        m.vis.headlight.diffuse[:] = rng.uniform(0.1, 0.5)

        # --- camera: near the nominal D435i (60%) or a free view of the table (40%).
        # Retry views that start inside / right behind something (D435i housing, tripod, an arm link)
        # or that barely show the table.
        for attempt in range(12):
            if rng.random() < 0.6:
                pos = nominal_pos + rng.normal(0, [0.04, 0.06, 0.04])
                aim = nominal_aim + rng.normal(0, [0.03, 0.04, 0.01])
                fov = nominal_fov + rng.uniform(-4, 6)
            else:
                az, el, dist = rng.uniform(-np.pi, np.pi), np.deg2rad(rng.uniform(30, 85)), rng.uniform(0.35, 0.75)
                aim = np.r_[rng.uniform(-0.1, 0.1, 2), 0.01]
                pos = aim + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                fov = rng.uniform(40, 62)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, look_at(pos, aim).flatten())
            m.cam_pos[cam], m.cam_quat[cam], m.cam_fovy[cam] = pos, q, fov
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera='rgbd')
            renderer.enable_segmentation_rendering()
            try:
                seg = renderer.render().copy()
            finally:
                renderer.disable_segmentation_rendering()
            renderer.enable_depth_rendering()
            try:
                depth = renderer.render().copy()
            finally:
                renderer.disable_depth_rendering()
            geom_px = seg[:, :, 0][seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM]
            counts = np.bincount(geom_px[geom_px >= 0], minlength=m.ngeom)
            if counts[table].sum() >= 0.12 * W * H and (depth < 0.12).mean() < 0.25:
                break

        # --- RGB from the same state as the segmentation
        rgb = renderer.render().copy()

        cal = CameraCalibration.from_mujoco(m, d, 'rgbd', W, H)
        lines, boxes = [], []
        for i in range(min(len(placed), N_TILES)):
            body = d.body(f'tile_{i}')
            Rb = body.xmat.reshape(3, 3)
            centre = body.xpos
            view = d.cam_xpos[cam] - centre
            if Rb[:, 2] @ view < 0.42 * np.linalg.norm(view):
                continue                                     # face points away, or is seen too edge-on (> ~65 deg)
            try:
                px = cal.world_to_pixel(local_face @ Rb.T + centre)
            except ValueError:
                continue                                     # behind the camera
            area = abs(cv2.contourArea(px.astype(np.float32)))
            if area < 60 or counts[faces[i]] / area < 0.5:
                continue                                     # too small, or mostly hidden
            x1, y1 = px.min(0)
            x2, y2 = px.max(0)
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W - 1), min(y2, H - 1)
            if cx2 - cx1 < 6 or cy2 - cy1 < 6 or (cx2 - cx1) * (cy2 - cy1) < 0.7 * (x2 - x1) * (y2 - y1):
                continue                                     # cut by the image border
            lines.append(f'{cls[i]} {(cx1 + cx2) / 2 / W:.6f} {(cy1 + cy2) / 2 / H:.6f} {(cx2 - cx1) / W:.6f} {(cy2 - cy1) / H:.6f}')
            boxes.append((int(cx1), int(cy1), int(cx2), int(cy2), CLASSES[cls[i]]))

        img, quality = photometric(rng, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        name = f'sim_{split}_{idx:05d}'
        if preview:
            for x1, y1, x2, y2, c in boxes:
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 1)
                cv2.putText(img, c, (x1, max(10, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
            cv2.imwrite(str(out / 'sim_preview' / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            cv2.imwrite(str(out / 'images' / split / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            (out / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
        print(f'{split} {idx} tiles {len(placed)} labels {len(lines)}', flush=True)
    renderer.close()
    scene.close()


def main():
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--so101', type=Path, default=here.parents[1], help='SO101-ARM repository (default: this checkout)')
    ap.add_argument('--tiles', type=Path, default=here / 'tiles_raw')
    ap.add_argument('--out', type=Path, default=here / 'data')
    ap.add_argument('--train', type=int, default=3000)
    ap.add_argument('--val', type=int, default=300)
    ap.add_argument('--workers', type=int, default=4, help='each worker holds one MuJoCo scene + GPU renderer')
    ap.add_argument('--preview', type=int, default=0, help='only render N labelled preview images')
    a = ap.parse_args()
    so101, tiles = a.so101.resolve(), a.tiles.resolve()
    missing = [c for c in CLASSES if not (tiles / f'{c}.png').is_file()]
    if missing:
        sys.exit(f'missing scans in {tiles}: {missing}')
    os.environ.setdefault('MUJOCO_GL', 'egl')

    if a.preview:
        (a.out / 'sim_preview').mkdir(parents=True, exist_ok=True)
        plan = [('preview', list(range(a.preview)))]
    else:
        plan = [('train', list(range(a.train))), ('val', list(range(a.val)))]
        for split, _ in plan:
            for sub in ('images', 'labels'):
                (a.out / sub / split).mkdir(parents=True, exist_ok=True)
                for f in glob.glob(str(a.out / sub / split / 'sim_*')):
                    os.remove(f)
    jobs = [(so101, tiles, a.out, split, idx[k::a.workers], a.preview > 0) for split, idx in plan for k in range(a.workers)]
    jobs = [j for j in jobs if j[4]]
    if a.workers == 1:
        for j in jobs:
            worker(j)
    else:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.workers) as pool:
            pool.map(worker, jobs, chunksize=1)


if __name__ == '__main__':
    main()
