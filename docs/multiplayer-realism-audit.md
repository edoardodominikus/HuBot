# HuBot multiplayer realism audit

12 December 2026. Scope covers the current working files, saved calibration, simulation traces, earlier hardware audits and offline tests. The local .git directory has no usable history. No hardware was accessed. This is a simulation assessment. The proposed changes below remain to be implemented.

## Implementation update

The measurements below describe the original multiplayer room. The revised room uses contact simulation for robot transfers, including the hanging flip. It checks the proposed RGBD mount and takes both rack views from one frame. Only the simulation layout changed. The first draw stack has more clearance. Human assists still require confirmation. Public tile and wall sensors remain virtual, and the room still reconstructs poses at game transitions.

## What the three systems demonstrate

1. [Multiplayer room](../scripts/play_table.py). Four seats, private human hands, practice players, legal actions, claim resolution, scoring, replacement draws, reconnects and next hands work at the game level. HuBot's hand is public for teaching. Opening hands and initial flower exchanges are already dealt. People explicitly trigger some actions and confirm assists. State lives in server memory. The room is useful for testing interaction and rules.
2. [Contact demonstration](../demos/live_table.py). The saved run at outputs/live_table/hand_20261212_162434 completed a scripted sequence with both arms, buffer verification, standing draw, rack operations and a shared Hu reveal. The script supplies the draw at a fixed spot, uses a selected tile sequence and extra cameras, and runs at most three robot turns. Reveal slot 11 recorded 8.5 mm maximum displacement of another tile. Preserve the contact skills and verification logic. Revalidate them in the multiplayer fixture. Its buffer is at (−68, −40) mm, while the contact demo uses (−60, −40) mm.
3. Physical system audit. Historical evidence supports left arm loose tile alignment, pickup and relocation. One successful hang flip was reported by the operator. Right arm air tests and calibration appear in the [dual arm audit](reports/MAHJONG_DUAL_ARM_AUDIT.md). I found no demonstrated right arm tile grasp, complete physical turn or four player physical hand. The real hardware skill still describes the right arm as unconfigured. Resolve the mismatch before enabling any hardware path.

## Reproduced failures

Run the [CPU diagnostic](../scripts/audit_player_geometry.py) from the project root with the lab environment and its existing external arm profiles.

```bash
PYTHONPATH=.:src .venv/bin/python -m scripts.audit_player_geometry
```

The test uses seed 24, dealer opening, both arms at the multiplayer park poses. Slot numbers follow the code, starting at one. Slot 17 is the draw slot at positive Y, on the robot's left. Use coordinates when labelling the physical rack. Each count is the number of unobstructed rays on a 9 by 9 grid inside the face. These are geometric samples, not recognition rates.

| View | Slot 1 | Slots 2 through 15, each | Slot 16 | Slot 17 |
| --- | ---: | ---: | ---: | ---: |
| Saved D435i geometry | 81 | 81 | 37 | 0 |
| Player view | 34 | 81 | 63 | 0 |
| Motion overview | 81 | 81 | 81 | 16 |
| Both virtual rack readers, each | 81 | 81 | 81 | 81 |

The saved D435i rays hit the left shoulder, upper arm and lower arm. The player view also hits the right arm. The room displays the player image separately but consumes the dedicated rack reader. Rescans can switch to another virtual lens. River readers look straight down from 650 or 580 mm. These views have no demonstrated physical equivalents in the current setup.

The D435i estimate uses the 20 November marker pose, RGB intrinsics and the empirical (+26, −1.3) mm correction as a translation into the arm frame. The correction may include grasp bias. The saved pose may be stale. Ray tests omit real depth holes, reflections, lens alignment errors, cable movement and human hands.

**Camera experiment.** None of 27 translations sideways and upward with orientation fixed cleared the rack. A virtual shift of 100 mm toward table center, 50 mm toward the robot's right and 100 mm higher, aimed at (−60, 0, 0) mm with level roll, cleared all 1,377 samples. It retained all 40 stack center projections and all four corners of the central 432 mm square. Only two outer table corners projected inside the image. Projection alone cannot establish visibility. The candidate may obstruct arm paths or shorten the projected glyphs. Treat it as a simulation candidate. Check every discard region, meld, buffer and flip station before choosing a mount.

**Pickup experiment.** The first right arm carry had 74 playback frames. In all 15 frames with the tile more than 5 mm above its starting center, only the fixed gripper body touched it. The moving jaw never contacted the target in the sampled carry. Maximum modeled penetration was 3.88 mm. This used the nominal source to isolate carry mechanics. It does not estimate real grip force or success probability.

## Work in priority order

| Priority | Gap and owner in code | Change and acceptance test |
| --- | --- | --- |
| 1 | [PlayerCameras.carry and draw](../demos/player_cameras.py) interpolate joints, close while descending, assign tile poses and snap to landing. The flip replays a cached successful isolated simulation. | Keep fast playback labelled. Add a persistent MuJoCo scene for validation. Start with the contact demo draw slot. Approach open, descend open, close at rest, verify opposing contacts, test lift, transport, lower onto support, open, retreat and settle. Drive actuators through physics steps. Leave tile poses untouched during manipulation. An intentionally missed grasp must leave the tile behind and stop the turn. |
| 1 | The two simulations use different fixtures and timing. The room can compress 60 seconds into one. | Share one measured layout, jaw geometry, arm bases, wrist mounts and camera calibration. Fit mass, friction, jaw compliance, servo lag and close width from measurements. Log simulated time separately from display speed. Check tracking, acceleration, contact loss, neighboring tile motion and final tilt throughout. |
| 1 | Safety and reach. Current waypoint checks do not certify swept paths. The real transit clearance of 20 mm is below a standing tile's 30 mm height. | Include both arms, fingers, held tile, rack, stacks, clamp and camera stand in path checks. Bind clients to verified arm identity. Allow one mover. Require the other arm parked and fresh buffer evidence before handoff. Stop on human intrusion or uncertain state. Use the existing hardware review process. |
| 1 | Camera realism and recovery. The current depth check samples only 3 by 3 center pixels within 4 mm of the expected plane. | Configure a single measured D435i and actual wrist views as decision inputs. Keep debug cameras display only. Compare face area, valid depth and stable labels across frames. Test a clear observation pose before changing the mount. Use wrist confirmation with finger masking for remaining gaps. Unknown or stale evidence must pause play. Never infer a hidden tile from the referee. |
| 2 | [GameServer.schedule_motion](../scripts/play_table.py) follows rules mutations. [PlayerCameras.arrange](../demos/player_cameras.py) reconstructs ideal poses. | Keep proposed, observed and committed states separate. Preserve body identity and accumulated drift. Confirm source vacancy, destination, identity when exposed, and unchanged neighbors before committing once. Inject drops, stale frames, duplicate commands and failed rescans. Recovery must preserve turn ownership and avoid a duplicate draw. |
| 2 | The 17 slot rack has 1 mm gaps. Loose tile pickup is insufficient evidence. | Verify each slot with both neighbors present, including edge slots and slot 17. Test removal, controlled face up discard, insertion, gap refill and regrip. Record wrong picks, displacement, topples, drops and cycle time per slot. Test offset and rotated tiles. |
| 2 | Full wall access and physical dealing remain unresolved. The earlier reach map excludes 1,376 of 3,025 square cm for both arms combined at its flat grasp criterion. | Begin with a helper supplied draw slot. Then test each stack and layer including tail replacements with full finger clearance. Identify assisted cells explicitly. Compare reachable draw stations or a feeder if independent wall access is required. Test flowers and exhaustion. |
| 3 | [Game decisions](../src/xlerobot_mahjong/player_table.py) compare scans with an authoritative hidden deal. Physical opponents can move outside designated cells. | Choose a physical referee workflow. For ordinary tiles with unknown human hands, track public events and confirmed robot observations. Reconcile the older tracker with flowers, wall count, added and concealed Kong, claim priority, scoring and dealer changes. Test simultaneous claims, human mistakes and missing observations. |
| 3 | Physical melds, Hu, multiplayer pacing and recovery lack sustained validation. | Test Chi, Pong, all Kong variants, robbing, replacement draws, winning discard retrieval and reveal. Persist events for restart. Disable teaching exposure for competitive play. Track assistance, scan latency, physical turn duration and interventions per hand. |

## Proposed demonstration sequence

1. With the existing saved scenes, make a deliberately missed pickup and an obstructed slot fail visibly. Validate both success and refusal paths.
2. Complete one assisted physical simulation turn from draw slot through buffer, flip, read, insert, discard, verify and refill. No scene reconstruction or unreported assistance.
3. Repeat three consecutive turns with both arms and varied slots, then add wall draws and claims. Measure all attempts, including aborts. Use the existing roadmap for hardware gates.
4. Verify current calibration and visibility on the real static table before any approved motion trial. Validate isolated skills before a supervised game with three people. A completed rules hand or a successful scripted trace alone cannot establish readiness.
