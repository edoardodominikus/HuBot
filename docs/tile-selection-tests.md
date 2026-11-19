# Selecting a requested Mahjong tile

The coordinator can now receive a face request such as `5p` (Five Dots), find an eligible observed instance, and physically move it. The physical instance ID and face type are separate. Two different free bodies can both be `5p`.

`TileState.identity` remains the unique physical instance used by the simulation backend. The new optional `TileState.tile_type` carries the face label. `OraclePerception` reads it from the scene configuration. Unknown face labels remain `None` and cannot satisfy a named request. The existing colored marker detector does not infer these face labels.

## Cases

| Case | Requested face | Required behavior |
| --- | --- | --- |
| pick_5_dots_left | 5p, Five Dots | Left arm picks physical tile 1 |
| pick_7_bamboo_right | 7s, Seven Bamboo | Right arm picks physical tile 3 |
| pick_east_right | 1z, East Wind | Right arm picks physical tile 2 |
| duplicate_5_dots_right | 5p, Five Dots | Right copy is selected while the left copy remains |
| duplicate_5_dots_left | 5p, Five Dots | Left copy is selected while the right copy remains |
| skip_unreachable_duplicate | 5p, Five Dots | Skip physical tile 0 beyond the arm's reach, select tile 1 |
| missing_red_dragon | 7z, Red Dragon | Report no matching observation without moving |
| only_other_arm_has_match | 7s, Seven Bamboo | Refuse a left arm request when only the right lane has matches |

The indices in this table are expected test outcomes, not instructions used by the selector. Requests, object identities and source poses are configured in `configs/tile_selection.yaml`. Each case starts independently with two arms and four face up physical tiles, with deterministic 1 mm source position jitter.

When several copies qualify, selection uses the lowest physical instance ID that passes the arm lane and pose IK checks. The preflight checks do not modify live robot state or advance simulation time. The motion controller still performs its sampled table and other arm collision checks before each joint trajectory. This is not a general collision planner for clutter.

## What counts as passing

A positive case must select the requested face and expected instance, establish physical bilateral jaw contact, lift the tile above the existing grasp threshold, place it within 15 mm of the target, and leave it flat on the table. No forbidden arm/table or arm/arm contacts or joint limit violations may be recorded. Other tiles are monitored during every controlled physics step and must remain within 2 mm of their starting centres. Expected refusal cases must leave joint positions, actuator targets and simulation time unchanged.

The tests check simulator poses and contact behavior, not merely the absence of an exception. No tile weld or pose assignment is used during manipulation. Positions are configured only before stepping each scene.

## Run

```bash
gpu-status
tspgpu -L mahjong-specific-tiles bash jobs/tile_selection.sh
```

That job executes the targeted tests, then records each case. To run one case:

```bash
gpu-status
tspgpu -L mahjong-east bash jobs/demo.sh select_tiles --case pick_east_right --headless --video
```

Omit `--headless` for the existing RGB preview. Use `--seed` to change the small deterministic source jitter. Outcomes, annotated before and after images, and videos for successful selection attempts are written under `outputs/tile_selection/CASE`. The summary separates physical placements from successful expected refusals. The refusal cases are not counted as successful grasps.

## Perception limit

These demonstrations use oracle observations. Labels, image circles and captions are simulator annotations, not detector output. The YOLO checkpoint remains downloaded but unevaluated. Its integration needs face class mapping, inference evaluation, camera geometry, instance association and a confidence based refusal policy. None of these oracle tests establishes visual recognition accuracy or hardware performance.

The selection scene uses a compact validated workspace with deliberately separated face up tiles. Selection from upright concealed hands, walls, occluded tiles and dense full table layouts has not been tested here.

## Verified results, November 7, 2026

All 8 scenarios passed. There were 6 verified physical placements and 2 successful expected refusals. These are distinct outcomes. Maximum placement error was 0.803 mm. Every positive case recorded zero forbidden collision steps and zero joint limit violation steps. Other tiles remained within the 2 mm movement limit throughout controlled motion.

| Case | Selected instance | Result | Error (mm) |
| --- | ---: | --- | ---: |
| pick_5_dots_left | 1 | Placed | 0.779 |
| pick_7_bamboo_right | 3 | Placed | 0.789 |
| pick_east_right | 2 | Placed | 0.750 |
| duplicate_5_dots_right | 2 | Placed | 0.750 |
| duplicate_5_dots_left | 0 | Placed | 0.803 |
| skip_unreachable_duplicate | 1 | Placed | 0.779 |
| missing_red_dragon | None | Refused without movement | Not applicable |
| only_other_arm_has_match | None | Refused without movement | Not applicable |

Job 29 ran nine targeted tests and generated the recorded case outputs. It completed with exit status zero. The reports, videos and annotated images are stored in `outputs/tile_selection`. Annotation positions and face labels come from oracle state. These results do not validate YOLO recognition.

The complete regression suite passed all 30 tests in job 30 after these changes. All managed jobs finished and GPU reservations were released.
