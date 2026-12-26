"""Make grasp_tile.new.py from grasp_tile.orig.py. Every replacement must match exactly once."""
s = open("grasp_tile.orig.py").read()
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)
r('''MIN_TIP_PATH_MM = 40
''', '''# Speed, part A (2026-12-16, from the 227 s run 20261216-141706). Commanded speeds stay within motion.json.
# The measured jaw tip sits up to 18 mm BELOW the commanded height while the arm moves and until the server's
# settle correction (the elbow and the lift sag 30 to 40 counts), so the fast heights keep that much to spare.
FAST_FLOOR_PICK = 0.052   # jaw tips at transit speed down to here near a pick: 34 mm with the sag, above a two tile
#                           stack (28 mm) and a standing hand tile (30 mm)
FAST_FLOOR_PLACE = 0.045  # ... and above a destination the depth camera saw empty: held tile bottom 20 mm up with the sag
LAST_STEP = 0.004         # a contact checked step takes a smaller remainder than this with it (at most 19 mm)
NEAR_RISE = 0.020         # moving up from the table: this far at NEAR_SPEED_RAW, then transit speed
NEAR_SPEED_RAW = 50
CORRECT_WHILE_LOWERING_MM = 6.0   # destination correction up to this is made by the first lowering move
MIN_TIP_PATH_MM = 40
''')
r('''    def move_tip_z(self, z, what, slow=True, contact=True):
        tip = self.model.tip(self.q)
        q, raw = self.plan([tip[0], tip[1], z])
''', '''    def move_tip_z(self, z, what, slow=True, contact=True, xy=None, **extra):
        """xy: jaw tip position to hold (default: where the tip is now). extra: speed, settle."""
        tip = self.model.tip(self.q)
        x, y = tip[:2] if xy is None else xy
        q, raw = self.plan([x, y, z])
''')
r('''            kw["contact"] = {"joints": CONTACT_JOINTS, "delta": g["contact_lag_delta_raw"]}
        return self.move(raw, what, **kw)

    def descend_to(self, z):
        while True:
            cur = self.model.tip(self.q)[2]
            if cur <= z + 0.002:
                return None
            nz = max(z, cur - DESCEND_STEP)
''', '''            kw["contact"] = {"joints": CONTACT_JOINTS, "delta": g["contact_lag_delta_raw"]}
        return self.move(raw, what, **dict(kw, **extra))

    def rise_to(self, z, what, settle=True):
        """Straight up from the table: the first NEAR_RISE at NEAR_SPEED_RAW, the rest at transit speed."""
        tip = self.model.tip(self.q)
        xy = tip[:2].copy()     # kept for both parts: the unsettled end of the first one is a few mm off
        if z - tip[2] > NEAR_RISE + 0.010:
            self.move_tip_z(tip[2] + NEAR_RISE, what, slow=False, contact=False, xy=xy, speed=NEAR_SPEED_RAW, settle=False)
        return self.move_tip_z(z, what, slow=False, contact=False, xy=xy, settle=settle)

    def descend_to(self, z, fast_to=None):
        """Slow steps down to z, contact checked below the tile top + CONTACT_ZONE. fast_to: first one settled move
        at transit speed to that height, never into the contact zone (it ends settled, so the first contact
        baseline is taken on a still arm)."""
        if fast_to is not None:
            nz = max(z, fast_to, self.top_m + CONTACT_ZONE)
            if self.model.tip(self.q)[2] > nz + 0.005:
                self.move_tip_z(nz, f"lower to {nz * 1000:.0f} mm", slow=False, contact=False)
                if nz <= z:
                    return None
        while True:
            cur = self.model.tip(self.q)[2]
            if cur <= z + 0.002:
                return None
            nz = max(z, cur - DESCEND_STEP)
            if nz - z < LAST_STEP:
                nz = z
''')
r('''    def carry_and_place(self, local, z_grip, hi):
''', '''    def carry_and_place(self, local, z_grip, hi, xy=None):
''')
r('''        self.move_tip_z(z_carry, "lift to carry height", contact=False)
        try:
            q_dest, raw_dest = self.plan_place(local, z_carry)  # from the real carry pose
            self.check_path(self.q, q_dest, low_ok_mm=z_carry * 1000 - 15)
        except Halt as exc:
''', '''        self.move_tip_z(z_carry, "lift to carry height", slow=False, contact=False, xy=xy, settle=False)
        try:
            try:
                q_dest, raw_dest = self.plan_place(local, z_carry)  # from the real carry pose
                self.check_path(self.q, q_dest, low_ok_mm=z_carry * 1000 - 15)
            except Halt:
                # The arm still sags a little without the settle: settle at the carry height and check once more.
                self.move_tip_z(z_carry, "settle at carry height", slow=False, contact=False, xy=xy)
                q_dest, raw_dest = self.plan_place(local, z_carry)
                self.check_path(self.q, q_dest, low_ok_mm=z_carry * 1000 - 15)
        except Halt as exc:
            if self.stop_requested:
                raise
''')
r('''        self.gate("Above the destination. Press c to lower the tile and let go.")
        r = self.descend_to(z_low)
''', '''        self.gate("Above the destination. Press c to lower the tile and let go.")
        z_fast = max(z_low, FAST_FLOOR_PLACE, self.top_m + CONTACT_ZONE)
        z_now = self.model.tip(self.q)[2]
        if z_now > z_fast + 0.005 or getattr(self, "place_correction_pending", False):
            # One settled move at transit speed: the small destination correction and the first part of the lowering
            # (never into the contact zone; if already that low, the correction alone at this height).
            z_to = z_fast if z_now > z_fast + 0.005 else z_now
            q_fast, raw_fast = self.plan_place(local, z_to)
            self.check_path(self.q, q_fast, low_ok_mm=min(z_to, z_now) * 1000 - 2)
            self.move(raw_fast, f"lower the tile to {z_to * 1000:.0f} mm")
            self.place_correction_pending = False
        r = self.descend_to(z_low)
''')
r('''        self.move_tip_z(TILE_TOP + self.hover_above, "rise", contact=False)  # the placed tile lies flat on the table
        self.snapshot("placed")
        self.go_home("tile moved")
''', '''        self.rise_to(TILE_TOP + self.hover_above, "rise", settle=False)  # the placed tile lies flat on the table
        self.snapshot("placed")
        self.go_home("tile moved", quick=True)
''')
r('''        self.place_mm = [float(model_xy[0]), float(model_xy[1])]
        q_dest, raw_dest = self.plan_place(local, z_carry)
''', '''        self.place_mm = [float(model_xy[0]), float(model_xy[1])]
        if d <= CORRECT_WHILE_LOWERING_MM:
            self.place_correction_pending = True
            return          # made by the first lowering move (carry_and_place), which plans to place_mm
        q_dest, raw_dest = self.plan_place(local, z_carry)
''')
r('''    def go_home(self, why=""):
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        lo = self.client.hello["ranges"]["gripper"][0]
''', '''    def go_home(self, why="", quick=False):
        """quick (only after a normal place, jaws empty and high): the gripper closes during the first move and the
        moves do not wait to settle, torque goes off at rest anyway. Stops and automatic returns use the plain way."""
        self.say("Returning to rest" + (f" ({why})" if why else ""))
        lo = self.client.hello["ranges"]["gripper"][0]
        if quick and self.model.tip(self.q)[2] >= self.top_m + 0.05:
            self.move(self.poses["hover_test"]["raw"], "move to hover_test", settle=False, gripper=lo)
            self.move(self.rest, "move to rest", settle=False)
            self.extended = False
            self.release()
            return
''')
r('''        r = self.descend_to(self.top_m + DRY_ABOVE)
''', '''        r = self.descend_to(self.top_m + DRY_ABOVE, fast_to=self.top_m + DRY_ABOVE)
''')
a = s.index('        self.gate("Press c to open the gripper.")\n'); b = s.index('        self.snapshot("jaws_open")\n')
s = s[:a] + '''        self.gate("Press c to open the gripper and move the fixed jaw beside the tile.")
        open_goal = min(self.a.open_raw, hi)
        need = self.grip_width + 2 * JAW_CLEAR_MM + 8
        fixed, moving = self.model.jaw_tips(self.q, open_goal)
        u = (moving - fixed)[:2]
        u = u / np.linalg.norm(u)
        side = tile_c - u * (self.grip_width / 2 + JAW_CLEAR_MM) / 1000
        z_now = self.model.tip(self.q)[2]
        z_low = min(z_now, max(self.top_m + CONTACT_ZONE, FAST_FLOOR_PICK))
        self.say(f"Opening the gripper and moving the fixed jaw beside the tile: "
                 f"{np.round((side - self.model.tip(self.q)[:2]) * 1000, 1).tolist()} mm")
        q2, raw2 = self.plan([side[0], side[1], z_low])
        self.check_path(self.q, q2, low_ok_mm=z_low * 1000 - 2)
        # Nothing is at this height, so the jaws open during the move; their width is checked before going down.
        g = self.move(raw2, "move fixed jaw beside the tile", gripper=int(open_goal)).get("gripper") \\
            or self.gripper(open_goal, "open gripper")
        self.grip_raw = g["pos"]
        fixed, moving = self.model.jaw_tips(self.q, g["pos"])
        u = (moving - fixed)[:2]
        width = float(np.linalg.norm(u)) * 1000
        u = u / np.linalg.norm(u)
        self.say(f"Gripper open at {g['pos']}: jaws {width:.0f} mm apart (need {need:.0f})")
        if width < need:
            raise Halt(f"jaws only open {width:.0f} mm; need {need:.0f} mm for a {self.grip_width:.0f} mm grip")
''' + s[b:]
r('''            self.move_tip_z(self.top_m + self.hover_above, "rise", contact=False)
            self.gate("Missed the tile. Press c to return to rest.")
''', '''            self.rise_to(self.top_m + self.hover_above, "rise")
            self.gate("Missed the tile. Press c to return to rest.")
''')
r('''        z_grip = self.model.tip(self.q)[2]
        _, R = self.model.gripper_pose(self.q)
''', '''        z_grip = self.model.tip(self.q)[2]
        xy_grip = self.model.tip(self.q)[:2].copy()
        _, R = self.model.gripper_pose(self.q)
''')
r('''        self.move_tip_z(z_grip + LIFT, "lift", contact=False)
        self.snapshot("lifted")
        if self.place_mm is not None:
            if self.carry_and_place(hold_local, z_grip, hi):
''', '''        near = {} if self.place_mm is None else dict(slow=False, speed=NEAR_SPEED_RAW, settle=False)
        self.move_tip_z(z_grip + LIFT, "lift", contact=False, xy=xy_grip, **near)
        self.snapshot("lifted")
        if self.place_mm is not None:
            if self.carry_and_place(hold_local, z_grip, hi, xy=xy_grip):
''')
r('''        self.move_tip_z(self.model.tip(self.q)[2] - LIFT + 0.002, "put down")
''', '''        # Back to the grip height itself: after an unsettled lift the measured height is not z_grip + LIFT.
        self.move_tip_z(z_grip + 0.002, "put down", xy=xy_grip)
''')
open("grasp_tile.new.py", "w").write(s)
