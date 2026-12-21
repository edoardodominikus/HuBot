# HuBot manipulation readiness: draw, flip, decide, discard, refill

December 17. No arm was moved for this audit. "Real" means a powered run with a log in `/mnt/hdd/mahjongbot/grasp_runs/`. "Planned" means solved on the calibrated arm models only, with no physics.

## Update later on December 17 (read this first)

The "Take a tile" tab now exists on the website (push one hand tile over, mark it, pick it up flat, left arm only). Code: `scripts/web_take.py`, `scripts/hand_move.FlatTake`, `scripts/hand_pick.plan_flat`. Tested with a fake motor server and a mock page. **No real arm has run the flat pick.** The running dashboard must be restarted before the tab appears.

Three claims in the first version of this report were wrong:

1. **The right arm cannot do push then pick.** With the whole row standing it can push H09 to H12 only (0.1 to 0.5 mm to spare), and pick a flat tile behind H01 to H06 only. There is no overlap. My earlier "right H04 to H12 to DH07" used the wall end grip and did not check the standing row.
2. **A pushed tile lands 27 to 37 mm behind its slot, not 22 mm** (real run 212029). One push from F(−42, 72) would overshoot DH01 by about 12 mm. F must move about 12 mm toward HuBot and be screened again. That screen has not been done.
3. **The left arm range is H05 to H17** for a single push with every neighbour standing (H16 has 0.1 mm to spare).

Flat pick plan screen (width grip with the balls, three turns and ±4 mm sideways): landing 32 mm behind passes H04 to H17, 37 mm passes H03 to H17, 27 mm passes only H17. So a tile that lands short is refused at Pick, with the reason shown. The descent stops 6 mm above the table. The only real evidence for that height is the flip fetch, and a dry run does not go below 55 mm, so it cannot show sag there.

## What changes the plan

1. **The drawn tile can be discarded without picking it up.** The flip can leave it standing just short of discard cell DH01, and one push, the same move as the hu reveal, lays it face up on the cell. The spot must allow for a landing of about 34 mm (see the update above).
2. **There are two planned ways to take a tile out of the hand.** Pinch it front and back, or push it over and pick it up flat. Neither has been tried on the real arm.
3. **Putting a tile into a packed hand is not realistic.** The real tiles stand 22.3 mm apart, so an empty slot leaves 0.3 mm per side. A 25 mm pitch gives 3 mm per side.
4. **The camera can only see four usable discard cells** (DH01, 02, 07, 08). That is four HuBot discards in a game unless something changes.

## 1. Readiness

| Primitive | Arm | Software | Real evidence |
| --- | --- | --- | --- |
| Upper wall pickup | right | `grasp_tile` | Yes. W01 and W02 placed, W05 lifted |
| Upper wall pickup | left | `grasp_tile` | Once (W39, run 200518) |
| Lower wall pickup | right | `grasp_tile` | Yes (W02, runs 200830 and 141706) |
| Lower wall pickup | left | `grasp_tile` | None found on this layout |
| Transport and flat placement | right | `grasp_tile` | Yes, face down. No automatic check of where it landed |
| Flip | left | `web_flip` | Hang flip worked on November 30. On the current website it stopped during the carry (run 202150) |
| Shared buffer placement | right | `grasp_tile` | Not at the new spot |
| Identify the face | camera | YOLO version 3 | Reads the standing hand live. Not measured for a flipped tile |
| Push a standing tile over | left | `hu_push` | Yes, 10 of 10 (run 212029). Only for printed hand slots so far |
| Pickup from the hand | left | `hand_move` (new) | **Never** |
| Discard face up | left | not connected | **Never** as a whole |
| Insertion | left | `hand_move` (new) | **Never** |
| Result verification | camera | partial | No automatic check after any move |

`hand_move` is tested against a fake motor server only. It has **no website button and no command line entry**, so it cannot move an arm yet.

## 2. Missing physical tests

Flip from the new buffer, one push onto DH01, buffer placement, both removal methods, insertion, face reading after a flip, and the left lower wall pickup.

## 3. Shared buffer and flip spot

Wherever the flip works in place near the hand, neither arm can take the standing tile away again. So the buffer and the flip spot are separate (table millimetres, marker at the origin):

| Place | Position | Job |
| --- | --- | --- |
| Buffer B | (−64, 54) | Right arm sets the drawn tile down |
| Flip spot F | (−42, 72), too near DH01 for the real landing | Left arm carries it here and flips it |
| Standing tile | (−51, 88), to move about 12 mm toward HuBot | Face toward HuBot |
| After one push | about (−17, 88) from here, past DH01 (−29, 88) | Face up |

Planned evidence:

1. The right arm carry check passes into B from W02 upper. An earlier spot 8 mm away passed from W01 to W06, both layers.
2. F passes the flip planner and the website's marker rule (at least 71 mm from the marker centre). The left arm can fetch from B to F.
3. The push plan at the standing tile passes, 20 mm from the hand. The left pinch there also passes, 10 mm from the hand.
4. The right gripper stays 12 mm from the hand while setting down at B.
5. The camera sees the whole standing face and the flat tile at DH01. This counts only the hand as an obstacle, not the arms.

Weak points:

1. B is 64 mm from the marker centre. The flip code distrusts the wrist fit inside 71 mm (errors of 8 to 30 mm seen in simulation). A spot at (−72, 54) avoids that but leaves only 5 mm to the hand.
2. F covers DH02 while a tile lies there. DH02 is free again once the flip is done.
3. F serves one push discard, because DH01 is then full. Later discards need the pinch to carry the tile to DH02, 07 or 08.
4. Whether the printed marks around B are enough for the wrist camera place check is unknown.

## 4. Hand removal

Either way, a different tile is never substituted. If no arm can reach a copy of the chosen face, the turn pauses and shows the best reachable choice with its cost. Positions must be measured (`scripts/hand_row.py`), because the real row drifts up to 9 mm.

**Method P, pinch.** One finger in front, one behind, tips at 21 mm, close with 15% torque, lift straight up, then carry.

| Arm | Planned slots at 23 mm pitch | Gap to neighbours |
| --- | --- | --- |
| left | H03 to H15 and H17 (H16 is 10° twisted, on the limit) | 5 to 8 mm in the model |
| right | H07 to H13 | 6 to 8 mm in the model |

The right arm can pinch a discard onto DH02 only. Risk: on the left the 4 mm balls make the pinch a hinge, which is what the hang flip relies on. A tile may swing while carried.

**Method T, tip then pick.** Push the hand tile over, then pick it flat by its 30 mm length and set it on the cell.

| Arm | Planned slots | Discard cells checked |
| --- | --- | --- |
| left | H05 to H17 | DH01, 02, 07, 08 |
| right | none (see the update above) | none |

It reuses the proven push. Untested on the real arm: the flat grip behind a standing row and the camera check above the cell with a tile in the jaws. The tile is found from two clicks on the overhead picture, and nothing checks the result by camera afterwards.

## 5. Flip

The existing hang flip. The tile ends standing with its face toward HuBot, which the overhead camera can read and the other players cannot.

## 6. Insertion

The pinch in reverse: carry at 62 mm, lower in contact checked steps, let go 1 mm up. The hand map (slot to face) changes only after verification, and the hand is never sorted. If the drawn tile is discarded there is no insertion.

This needs a 25 mm pitch. With 16 tiles from y = −140 to 235 mm the left arm can plan a pinch on all 16. The costs:

1. `hu_push`, `hand_row` and `layout_register` use the printed H cells, so the hu reveal must be adapted and checked again.
2. The row reaches further toward the left arm and the left opponent's rack. Not collision checked against that rack.
3. The resting left arm already hides H17 from the camera.

## 7. Predictive discard (`src/xlerobot_mahjong/predictive_discard.py`)

1. Before the draw, every possible incoming face is tried: hu, or the best discard. Weights are the copies HuBot has not seen, plus the flowers.
2. Order: fewest tiles to go, then most unseen improving tiles, then most copies already on the table (the only defensive measure, a tie breaker). Waits are listed when the hand is waiting.
3. If the drawn tile is exactly as good as the best hand tile, the drawn tile goes.
4. After the face is confirmed: hu first, then a possible kong (you decide), then the ranking on the real hand.
5. It takes about 1 s. It does not model opponents' hands or scoring value. It does not prepare motion plans in advance.

## 8. State machine (`src/xlerobot_mahjong/turn_cycle.py`)

```
AWAITING_DRAW
  DRAW_TILE (right) → PLACE_IN_BUFFER (right) → FLIP_TILE (left) → IDENTIFY_TILE
      face unsure → pause        flower → pause, then replacement from the tail
  DECIDE → hu: stop for the reveal
  drawn tile, DH01 free:  DISCARD (push) → VERIFY_STATE → commit
  drawn tile, other cell: PICK (F) → DISCARD → VERIFY_STATE → commit
  hand tile:              PICK (slot) → DISCARD → PICK (F) → INSERT (slot) → VERIFY_STATE → commit
```

The game record advances only after a camera step succeeds. A failure or timeout pauses the turn. Verification cannot be skipped. The module needs a backend that runs each step. Only a scripted test backend exists.

## 9. Duration of one turn

| Part | Seconds | Basis |
| --- | --- | --- |
| Draw from wall to buffer | 150 to 230 | measured, four runs (both arms, mostly right) |
| Fetch and flip | 150 | measured, November runs with a carry first |
| Read and decide | under 10 | estimate |
| Push the drawn tile to DH01 | about 60 | estimate from the hu push |
| Take and discard a hand tile | about 150 | **estimate, never run** |
| Take the drawn tile and insert | about 120 | **estimate, never run** |

Drawn tile discarded: about 7 minutes. Hand tile replaced: about 10 minutes.

Speed: a profile activation at 22:25 on December 16 set right arm streaming back to 20 counts/s, so its straight line glide is off. Descents are 20 counts/s on both arms. I changed no limit. Overlapping the two arms and planning ahead are not built.

## 10. Order of work and supervised tests

Every powered run needs your go.

| Test | What | Pass when | Needs |
| --- | --- | --- | --- |
| A | Right arm: one wall tile to B with the website destination | 3 of 3 within 8 mm and 10°, nothing else moved | available now |
| B | Left arm: "Flip a tile" on it. The website picks the spot itself | 3 of 3 standing, face read with confidence 0.8 or more | available now |
| S | MuJoCo run of the pinch with contact and the ball hinge | tile lifted and inserted without touching neighbours | to be written |
| G1 | Flip at F, then one push | face up within 8 mm of DH01, 3 of 3 | F choice and a one tile push in the website |
| T1 | "Take a tile" tab: push dry run, push, pick dry run, pick | 3 of 3, neighbours move under 2 mm | dashboard restart |
| C0 | `hand_move` dry run over one lone tile | both fingers straddle it, by eye | S, website button |
| C | Pinch one tile: alone, then between neighbours | 3 of 3 lifted, neighbours under 2 mm | C0 |
| D | Carry it to a cell | face up within 8 mm, 3 of 3 | C or T1 |
| E | Insert at 25 mm pitch | within 3 mm and 5°, neighbours under 2 mm | C |
| G | Full drawn tile branch | A, G1 and camera state equals game state | G1 |
| H | Replacement branch | D and E with no correction | E |
| I | One full turn | camera state equals game state | H, verification |
| J | Three turns in a row | no hand correction | I, more discard cells |

Record for every test: run folder, before and after pictures, neighbour shifts, seconds per step, contacts, temperatures.

Software still to build:

1. A one tile push at a measured point, reusing `HuPush` with its sag correction.
2. A choice of flip spot F in the website flip.
3. Website button for `hand_move` with a dry run lock. Another session is editing `web_motion.py` now.
4. Real backend for `turn_cycle`.
5. Camera verification of discard cell, hand row and neighbour shift.

**Not started from your request:** the dashboard view (none of section 10 is drawn), planning ahead and overlapping the arms, preparing motion plans for likely discards, and the MuJoCo test.

## Decisions for you

1. Stand the hand at a 25 mm pitch? Without it, insertion is very unlikely to work.
2. Removal method: T is now built for the left arm and is the next thing to test (T1). P is still needed for insertion.
3. Four visible discard cells: move discard rows into camera view, accept manual clearing, or demo only a few turns?
4. Right arm streaming: keep 20 counts/s, or go back to 100?
