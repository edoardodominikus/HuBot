# LACK table and one SO-101 arm

The [IKEA LACK 104.499.09](https://www.ikea.com.tw/en/products/sofa-tables/sofa-tables-and-side-tables/lack-art-10449909) is 55 × 55 cm and 45 cm high. The [scene preset](../configs/lack_single_arm.yaml) uses that footprint and height. World zero is the tabletop center at its top surface. In the workbench preset, the arm sits at the middle of the negative X edge, facing into the table. Its base origin is 20 mm outside the edge and 10 mm above the tabletop. Top thickness (50 mm), leg width, mount dimensions and base position are estimates. The black clamp is a visual mockup. The table is rigidly fixed in simulation, so clamp slip, tabletop deformation, table movement and tipping are outside this test. IKEA describes the top as a honeycomb construction. Check the planned clamp against a load bearing support or use a separate rigid arm support before running the real arm.

The fixture records a nominal clamp size of 5 inches (127 mm). The drawing represents a generic edge clamp. The actual jaw opening, throat reach, pad positions and orientation still need measurements or a side photo with a ruler.

The tiles have a 22 × 30 mm face, a thickness of 14 mm and a matcha green layer 7 mm thick. The back color is approximated from the supplied side photo. Mass and friction remain provisional. Each tile uses one rigid collision box.

## Player camera placement

The [player layout](../configs/lack_player.yaml) uses the same LACK and measured tiles. It shows a 13 tile upright hand facing the robot, three other hands with their backs toward the table, stacks two tiles high and one discard. All 136 tiles are represented as physical bodies. This is a playing snapshot based on the reference image. It uses photographic textures for all faces in the robot's hand.

Put the camera on the robot side. In the verified preview, the lens is 27 cm above the tabletop (72 cm above the floor), 27.5 cm back from that edge and 1.5 cm off the edge midpoint toward the side opposite the arm. Aim across the table and about 26° below horizontal. Mount the SO-101 base 17 cm along the edge from the midpoint to leave the sight line clear. It parks out toward that corner. The original centered mount blocked multiple hand faces at this angle. Use the annotated overview to see the direction of the offset.

At 960 × 720 with 42° vertical field of view, all thirteen hand faces fit in frame with the arm parked. Each face is about 46 to 48 pixels wide. The simulated median optical depth per hand tile is between 42.1 and 42.8 cm (re-run with 14 mm tiles, 2026-11-26). Check the specific camera's depth range around that distance before finalizing the mount. The arm can enter the view during motion. This preset verifies camera visibility and a stable playing arrangement. Grasping upright tiles, drawing from the wall and reaching the full hand from the shifted base still need testing.

```bash
env -u CUDA_VISIBLE_DEVICES bash jobs/lack_setup.sh --layout player
```

Outputs go to `outputs/lack_player_setup` and include `player_rgb.png`, aligned `player_depth_m.npy`, `setup.png` and per tile visibility in `report.json`.

## Overhead workbench camera

Start with the RGB‑D lens 55 cm above the tabletop (1.00 m above the floor), pointed vertically down. Align it with the midpoint of the robot edge and move 17.5 cm in toward the center of the table. Use a rigid overhead boom or independent stand, preferably from the side opposite the arm's parking motion. Check boom, camera body and cable clearance through the full arm motion. The virtual lens has a 54° horizontal and 42° vertical field of view at 960 × 720. At 55 cm this gives a 56 × 42 cm footprint centered on the work area and a 22 mm tile spans about 39 pixels. The outlined 24 × 19.5 cm camera area is a coverage target. Only the demonstrated relocation was verified for reachability.

Use the camera model's actual intrinsics and its reliable depth range to confirm or adjust this pose. Check visibility at the intended RGB and depth streams, and align the depth map to RGB. Calibrate the camera to the table with a known pattern or fiducial board, then measure the arm base pose in that same frame. Capture a frame with the arm parked to the side, move the arm, and return it to park before taking a verification image. The two RGB images show how the arm can occlude the center tile when it is in its home pose.

## Tile photos

The supplied photos in `assets/mahjong_tiles` provide ten distinct faces. The scene displays all ten. `scripts/prepare_lack_tile_photos.py` uses hand marked corners on the three front views to rectify and crop the faces. The source JPEGs are preserved.

The textures are in `assets/textures/lack_tile_photos`, named by identity, for example `5p.png`, `7m.png` and `4s.png`. Additional identities can use a cropped PNG under the same naming scheme. Missing identities fall back to procedural artwork. For additional photos, use diffuse light and keep all four corners in the frame. Keep separate photos of loose tiles on the real table for evaluating recognition.

## Run and inspect

```bash
bash scripts/setup.sh
env -u CUDA_VISIBLE_DEVICES bash jobs/lack_setup.sh
```

The command above uses CPU Mesa rendering. The launcher can also run as a reserved GPU job using the existing shared wrapper when the GPU queue is available. The demo records overall progress. Use `--preview-only` to capture the camera without running the relocation. Outputs are in `outputs/lack_setup` and include aligned RGB, floating point depth in metres, a depth preview, and a report with camera geometry and manipulation metrics. Depth is from simulated geometry. It does not model real sensor noise, infrared response or the depth camera's minimum range.

The one arm physically moved Five Dots from 15.0 cm to 22.0 cm inward from the arm side edge, with 0.81 mm horizontal error and zero recorded arm versus tabletop collisions or joint limit violations during relocation. The other nine tiles showed zero measured net displacement. All ten tile centers were visible in the parked RGB‑D capture. The grasp used the simulator tile pose.

## Upright hand grip test with the original mount

The player fixture keeps the arm at the original mark, 17 cm left of the edge midpoint. The simulated base origin is 2 cm outside the tabletop edge and 1 cm above its surface. It assumes a rigid base at that pose. The supplied photo shows a screw clamp. Its throat depth, pad location and resulting support stiffness have not been measured or modeled.

The centered row was tested at 8, 10, 12, 14 and 16 cm from the edge. Moving a centered row farther in did not give a full hand. At 12 and 14 cm, the straight and tilted grasp trials together picked up slots 1 through 11, counted left to right. Slots 12 and 13 failed both tested approaches. At 16 cm, the nearby wall and the longer reach make this arrangement less useful.

The layout that picked up all 13 had the row 12 cm inward, with its midpoint 7 cm left of the table midpoint. The seventh tile sits at that mark. Tiles stood upright with approximately 1 mm gaps. Tile centers extend from 20.8 cm left to 6.8 cm right of the table midpoint. Every slot was tested independently with all other tiles and walls present. Each success retained physical contact on both jaws for the full 200 ms hold. The minimum lift was 48.3 mm, maximum other tile movement was 0.59 mm, and the passing attempts recorded no arm versus tabletop collisions or joint limit violations. This tests removal from the row, through the lift. A subsequent discard or reinsertion was outside this test.

The higher player camera shows the shifted row with all faces visible when the arm parks. Its lens is 38 cm above the tabletop, 21.5 cm behind the edge and 1.5 cm right of the edge midpoint. It points approximately 38° down, toward a point near the center of the table. Check the actual camera image and arm clearance before fixing either stand in place.

```bash
env -u CUDA_VISIBLE_DEVICES bash jobs/lack_upright_grip.sh \
  --depth-cm 12 --shift-left-cm 7 --tilts 0 10 --render \
  --output-dir outputs/lack_upright_grip/shifted
```

The numerical report, a held tile example, a parked RGB preview and the annotated tape positions are in `outputs/lack_upright_grip/shifted`. The fixture restores the initial scene between attempts so each test starts with a full hand. It uses simulator tile poses for grasp planning.

## Two arms at the same player edge

The optional dual fixture keeps the left SO-101 at its original 17 cm mark and places the second SO-101 17 cm right of the midpoint on the same edge. The base centers are 34 cm apart. Both face into the table and park toward their respective corners. The 13 tile hand is centered on the edge midpoint, 12 cm inward, with the same 1 mm gaps. The RGB‑D lens is centered laterally, 38 cm above the tabletop and 21.5 cm back from the player edge, tilted down approximately 38°.

```bash
env -u CUDA_VISIBLE_DEVICES bash jobs/lack_upright_grip.sh \
  --dual --depth-cm 12 --tilts 0 10 --render \
  --output-dir outputs/lack_dual_upright
```

The scene was reset to the full hand before each attempted lift. Each trial moved one arm while the other remained parked. All 13 slots passed through physical contact. The left arm covered slots 1 through 7 and slot 11. The right arm covered slots 8 through 10 and 12 through 13. The minimum lift over the hold was 45.46 mm, and the maximum movement of another tile was 0.88 mm across passing attempts. Those attempts recorded zero arm versus arm and arm versus table collision steps and zero joint limit violations. The camera showed all 13 faces when both arms were parked. The parked view, two example lifts and per slot trial report are in `outputs/lack_dual_upright`.

This checks access to each upright tile with both arms present. It leaves simultaneous motion and a full draw and discard sequence for separate tests. The clamp blocks are schematic and the real support and depth quality require a hardware check.

## D435i on the Benro TSL08AS2CSH

The [D435i profile](../configs/lack_d435i.yaml) places the color lens over the player edge midpoint, 21.5 cm back and 38 cm above the tabletop. This is 83 cm above the floor on a 45 cm LACK. Aim roughly 38° down toward the center of the table. The rear faces of both mounting flanges sit flush with the player edge. The centered 13 tile row is 17.1 cm into the table.

The [Benro TSL08AS2CSH](https://benrousa.com/slim-tripod-kit-with-s2csh-head-aluminum/) has an S2CSH pan and tilt head and a 1/4"-20 quick release camera screw. The [D435i](https://www.realsenseai.com/products/depth-camera-d435i/) uses a matching bottom mount. Secure the camera to the plate, lock the plate on the head, open the legs and place the stand on the floor. Center the color lens between the two arms, then check the height with a tape measure. Lock the leg sections. Use live RGB and a tape mark at the center of the table to fine tune the tilt and roll, then lock the head. Leave the USB cable slack at the camera and route it clear of the arm paths.

Start RealSense Viewer with USB 3. Try color and depth at 848 × 480 and 30 FPS. With both arms parked, verify sharp tile faces and stable depth in the middle of each face, particularly at the ends of the row. In the perception program, align depth to color and calibrate the color camera to the tabletop and robot bases. Mark the three tripod feet and recheck calibration if the camera or table moves.

```bash
env -u CUDA_VISIBLE_DEVICES bash jobs/lack_d435i.sh
```

The simulation uses a nominal D435i 90 × 25 × 25 mm housing, 42° vertical RGB coverage, separate 58° stereo coverage, a 50 mm stereo baseline and the nominal 15 mm RGB to depth offset. Depth below the manufacturer's 195 mm MinZ at 848 × 480 is masked. The simulated left and right depth views approximate common visibility, then valid samples are reprojected into the RGB frame. The [D400 datasheet](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf) describes optical families and mode specific minimum depth. The [manufacturer camera description](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d435.urdf.xacro) provides nominal offsets. It is used as a dimensional reference and requires no ROS installation.

The tripod uses Benro's published leg diameters with a schematic head and an estimated foot spread. The rig is fixed for visualization. This does not validate hardware collision clearance or simulate infrared stereo matching, reflected light, sensor noise or the IMU. The sensor calibration shipped with your actual D435i is the source for real alignment.

In the parked MuJoCo scene all 13 tile faces were in frame, with aligned depth on their visible pixels. The report includes depth and visibility for each tile. In `outputs/lack_d435i`, `rig_overview.png` shows the full tripod, D435i housing, both arms and the tabletop. `camera_detail.png` shows the front of the camera mounted on the tripod head. `rgb.png` and `depth_aligned.png` show the simulated sensor views.

Both arms use a matte black body, ivory fingers and dark grip faces based on the hardware photo. `gripper_detail.png` shows the jaw finish and the wrist camera mount. The colors are applied to the pinned visual meshes. The grip faces are an appearance approximation. The simulator retains the stock jaw contact geometry and friction.

### Live camera alignment on Linux

```bash
.venv/bin/python scripts/d435i_preview.py
```

Use the desktop OpenCV environment created by `scripts/setup.sh` and have FFmpeg installed. The preview finds the D435i RGB and depth nodes. Close other camera viewers before opening it. Press `Q` or `Esc` to quit. Use `--snapshot outputs/lack_d435i/live_alignment.png` to save the view without a desktop window.

Place ArUco ID 0 flat at the center of the table and keep the arm clear of the marker. Follow the on screen tilt and pan prompts until the marker's yellow center meets the cyan RGB crosshair, then lock the head and check it again. Keep the lens at the measured height and setback. The degree values estimate small adjustments using the D435i's nominal RGB field of view. Change `--marker-id` and `--dictionary` if the printed marker uses different values.

The depth panel shows native depth with yellow nearer and black where data is missing. It runs alongside the RGB stream for visual inspection. Use the actual stream intrinsics and a separate camera pose measurement for robot calibration.

### Measure the camera pose from the center marker

Keep the original 96 mm black square (ID 0, DICT_4X4_50) flat at the table center in its original orientation. The white margin does not count toward the width. The printed top points away from HuBot. Lock the camera mount and close other camera viewers. For the same D435i and the original 1280 × 720 RGB mode, run this from the project root.

```bash
.venv/bin/python scripts/d435i_table_pose.py --saved-intrinsics
```

This reuses the lens parameters only. The camera position and rotation are measured again. If the camera was replaced, use an environment with pyrealsense2 and omit `--saved-intrinsics` to read factory intrinsics. For a different black square width, pass `--marker-mm` with the measured value.

Each run creates a folder under `outputs/lack_d435i/` with the RGB frame, `overlay.png` and `marker_pose.json`. The script requires at least 20 of 30 frames with marker RMS at most 1 pixel. It rejects runs with more than 5 mm spread along any camera coordinate or more than 2 pixels of corner movement relative to the median. These are repeatability checks. Compare the yellow outline with the visible edges of the 550 mm tabletop, check the axes, and verify a separate known point near the rack. A shifted marker or incorrect size can still yield a low RMS.

The file describes the RGB camera relative to the table marker. Use aligned depth with this frame. Native depth has its own camera frame. The script leaves the active configuration unchanged. Check table registration and measure the arm correction for the new pose before using it for manipulation. The previous correction belongs to the old pose. For an offline preview only, add `--image outputs/lack_d435i/first_pick_camera/rgb.png`. This produces `preview_pose.json` instead.

## Direct G clamp preview and arm coordinates

The latest D435i scene shows each stock SO-101 mounting flange seated directly on the LACK with a schematic G screw clamp. The mock blocks and separate arm plates are removed from this scene. The clamp jaws, openings and spindle geometry are illustrative. MuJoCo fixes the bases in place and does not test clamp holding force or the honeycomb tabletop.

The coordinate origin is the center of the 55 × 55 cm tabletop at its top surface. Positive X points away from the player, positive Y points to the player's left, and positive Z points up.

| Point | X from center | Y from center | Z above tabletop |
|---|---:|---:|---:|
| Left arm model base origin | -25.26 cm | +17.00 cm | 0.24 cm |
| Right arm model base origin | -25.26 cm | -17.00 cm | 0.24 cm |

The back of each stock mounting flange aligns with the straight player edge between the two corners, and the full flange footprint fits on the tabletop. The previous layout aligned the controller bracket with the edge and left the flange 8.62 mm inset. With the flange flush, the controller bracket projects 8.62 mm and the upper motor holder projects 4.80 mm beyond the edge above the tabletop. The overhead `base_alignment.png` and the mesh measurements in `report.json` show the distinction.

The model origins are 2.24 cm inside the player edge and 2.4 mm above the tabletop. Each origin is 30.45 cm from the table center in plan view, and the bases are 34 cm apart. The lateral marks are each 10.5 cm from their nearest corner. The shoulder rotation axis projects about 6.12 cm inside the player edge on each 17 cm line.

Moving the bases fully onto the table reduced clearance at the previous 12 cm hand row. The revised fixture uses a centered row 17.1 cm from the player edge, a near wall centerline 24.0 cm from the player edge, and a right wall centerline 7.2 cm from the right side. Move the right wall 2.0 cm outward from the initial placement to clear the right arm's approach.

All 13 upright positions passed in MuJoCo with the flanges flush. Each test reset the full hand and moved one arm while the other stayed parked. The passing grasps held both jaws in contact for 200 ms, lifted the tile at least 45.39 mm and moved other tiles by at most 0.57 mm. The left arm took slots 1 to 7 and the right arm slots 8 to 13. No arm versus arm collisions, arm versus tabletop collisions or joint limit violations occurred in the passing trials. With both arms parked, the D435i render framed all 13 faces and showed at least 95.2% of each face.

```bash
env -u CUDA_VISIBLE_DEVICES bash jobs/lack_d435i.sh
env -u CUDA_VISIBLE_DEVICES bash jobs/lack_upright_grip.sh \
  --dual --direct-clamp --depth-cm 17.1 --near-wall-inward-cm 5.1 \
  --right-wall-outward-cm 2 --tilts 0 10 --render \
  --output-dir outputs/lack_dual_flush/black_and_ivory
```

## Discard and draw from the wall

```bash
bash jobs/lack_wall_turn.sh --video
```

The simulation runs two independent episodes of the same 136 tile layout with both arms installed. The left arm discards the four of dots from slot 2 and draws the upper tile from the left end of the near wall. The right arm discards the honor tile in slot 13 and draws from the right end. Each arm tips its own discard face up and places the drawn tile face down on the blue staging square. The scene resets between arms and the other arm remains parked.

The demo uses simulated tile poses for motion targets. The gripper lifts and moves each tile through contact. Each episode checks lift height, simultaneous contact on both jaws, the final tabletop placement and face orientation, the displacement of other tiles, collisions with the table or other arm, and joint limits. The full turn is validated for these two selected hand slots and two wall endpoints. The wider 13 slot benchmark tests grip and lift.

Each arm gets a video, snapshots of the hand, discard, wall lift and final layout, and a JSON report under `outputs/lack_wall_turn`. Use `--arm left` or `--arm right` for one episode.

## Reveal the drawn tile in the hand

```bash
bash jobs/lack_wall_turn.sh --reveal --video
```

The right arm discards slot 13, draws the top tile from the near wall, stands it up against the tabletop and regrips it twice to turn the face toward the player. Between steps it lifts clear of the tiles and moves directly to its next approach. It parks once after placing the tile upright in the vacant slot, so the D435i has a clear view. The simulation checks both regrips, final orientation, slot error, other tiles and collisions on the same turn.

The simulated D435i RGB view reads the vacant slot after it is refilled. It projects the configured slot into the image, rectifies the face and compares the pixels with the simulated Mahjong templates. The known tile identity is used to score the result. Motion targets use simulator poses. This case covers the right arm, slot 13 and the simulated 8 bamboo face.

The replay, final RGB frame, enlarged tile face and report are under `outputs/lack_wall_reveal/right`.
