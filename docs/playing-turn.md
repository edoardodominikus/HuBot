# A physical draw and discard turn

The new `demos.playing_turn` demonstrates one ordinary player turn after the opening deal. It draws a tile, chooses a requested discard, physically places that discard, and restores the hand arrangement. The state only advances after a manipulation passes the existing physical grasp and placement checks.

For a Taiwanese hand, the count is 16, then 17 after drawing, then 16 after discarding. For the 13 tile mode, it is 13, then 14, then 13. The dealer's first discard, winning, claims, kongs, flower replacement and scoring are outside this small turn controller.

## Implemented actions

1. Start with the configured hand and one separate draw tile.
2. Check that the requested discard can be selected from the reachable active hand slots or the incoming tile. Refuse an unavailable request before drawing.
3. Pick the incoming Five Dots tile using gripper contact and move it from the draw source to a staging location.
4. Confirm the draw and add that physical instance to the hand. This raises the hand count by one.
5. Select and physically move the requested discard to the discard region.
6. Confirm the discard and remove that physical instance from the hand.
7. When an existing hand tile was discarded, move the drawn tile from staging into the newly empty hand slot. When the drawn tile itself was discarded, leave the original hand unchanged.
8. Check the final hand identities, instance membership, placement errors and retained tile positions before completing the turn.

`PlayerTurn` in `src/xlerobot_mahjong/turns.py` is independent of MuJoCo. It enforces turn order and prevents duplicate draws, discarding tiles not in the hand, or completing with the wrong hand count. It is not a strategy or complete Mahjong game engine.

## Practice fixture and limits

All hand tiles are physical free bodies. Two face up tiles are in reachable work slots. The remaining 11 or 14 tiles stand upright in a reserve row. This is a deliberately accessible practice arrangement, not a normal concealed hand in which every tile stands in a dense row. Tiles in the reserve row cannot be chosen by this demo's discard selector. Their poses are monitored so the active arm must not disturb them.

The incoming tile is presented face up at a draw station. Extracting a top tile from a two high wall, revealing its face and handling it in a dense upright hand remain unimplemented. The known physical tile dimensions are unchanged. The table is 0.70 × 0.72 m to support the reserve row, while arm actions remain within the compact negative Y workspace.

All identity and pose observations are oracle observations from the simulator. The requested discard is scripted, not chosen by a Mahjong strategy model. The downloaded YOLO checkpoint is not run. Camera frames and captions must not be interpreted as detector outputs.

No tile is teleported or welded during the turn. Initial poses are assigned only before stepping. If an operation fails, the script stops and records its current phase. It does not undo the failed action by moving objects directly or silently continue to a successful result.

## Configuration and commands

`configs/playing_turn.yaml` sets the two active hand slots, their identities, the draw tile and source, staging position, discard target and reserve row. The current hand contains One Character (`1m`) and Seven Bamboo (`7s`) in the active slots, and the incoming tile is Five Dots (`5p`).

```bash
gpu-status
tspgpu -L mahjong-turn bash jobs/demo.sh playing_turn --hand-size 16 --discard 1m --headless --video
```

This keeps the drawn Five Dots tile and discards One Character. Use `--discard 5p` to discard the drawn tile immediately. Use `--hand-size 13` for the smaller hand. Omit `--headless` for the existing RGB preview.

The test and recording job runs both choices for both hand sizes:

```bash
gpu-status
tspgpu -L mahjong-turn-tests bash jobs/playing_turn.sh
```

Outputs are under `outputs/playing_turn/handN_discard_TYPE`. Each successful case has `turn.mp4`, initial and final images, images for each physical phase, and a `result.json` with operation metrics and hand state history.

## Acceptance checks

Each transfer must pass bilateral gripper contact and lift verification, final placement tolerance, forbidden contact checks and joint limit checks. The turn additionally requires the expected hand identity multiset, a valid final hand count, final discard location, replacement hand slot location and less than 2 mm displacement of nonselected tiles. Expected refusal tests require unchanged actuator targets, joint state and simulation time.

## Verified results, November 7, 2026

Four complete physical turns passed, covering both hand sizes and both discard choices. They contain 10 verified contact based transfers. Maximum per transfer placement error was 0.827 mm. All transfers recorded zero forbidden collision steps and zero joint limit violation steps.

| Hand size | Discard | Count sequence | Transfers | Outcome |
| ---: | --- | --- | ---: | --- |
| 13 | 1m | 13 → 14 → 13 | 3 | Passed |
| 13 | 5p | 13 → 14 → 13 | 2 | Passed |
| 16 | 1m | 16 → 17 → 16 | 3 | Passed |
| 16 | 5p | 16 → 17 → 16 | 2 | Passed |

Job 31 passed seven targeted tests and recorded all four turns. Expected refusal and turn order tests also passed. The active area remains a practice arrangement using oracle observations. These results do not establish wall extraction, tile flipping, camera recognition or dense concealed hand manipulation.

The complete regression suite passed all 37 tests in job 32. Its final recording confirms the 16 → 17 → 16 sequence. A saved unavailable discard request was refused before drawing, with unchanged robot state and simulation time. The job completed with exit status zero and released its GPU reservation.
