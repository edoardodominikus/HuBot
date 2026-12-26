# How the Mahjong system works

This guide follows a tile from the table to the game state and then to the robot's decision. For setup and runnable examples, start with the [README](testbed-guide.md#mahjong-simulation).

## Which demo should I run?

Run from the repository root with the simulation environment installed.

| Question | Command | What supplies the game events |
| --- | --- | --- |
| How does the automatic MVP choose and refill slots? | `.venv/bin/python -m demos.left_arm_round --auto-round --tile-seed 867 --video` | The fixture supplies the deal and opponent moves. The strategy ranks tile faces and the arm checks reachability before picking a slot. This seed demonstrates slots 9 and 16. |
| Can the robot physically finish its own Pong and discard from slot 15? | `.venv/bin/python -m demos.contact_claim_round --video` | The fixture supplies the deal and opponent actions. MuJoCo verifies gripper contact and placement for the robot's moves. The arm takes the claimed East, exposes the group, then tips and regrips White Dragon to place it in the public discard area. |
| Can a camera recognize an opponent's claim without someone typing it? | `python -m demos.left_arm_round --auto-round --silent-claims --claim-view player --video` | The fixture supplies the pending discard and moves the opponent's tiles. Camera detections supply the evidence for accepting that claim. Use the [optional vision environment](yolo-testing.md). |
| Can I test just the turn changes or decisions, without video? | `.venv/bin/python -m demos.game_state --claim-demo` or `--robot-claim-demo` | The first supplies simulated detections. The second tests the strategy's choice to claim or pass. |
| Can I see the robot choose claims in a shuffled game? | `.venv/bin/python -m demos.random_hand --robot-strategy --claim-pad --seed 274` | The [pinned mAIjong engine](../requirements-maijong.txt) supplies legal actions. Seat 0 uses the shared strategy. The transfer pad checks pickup and release of the incoming claimed tile. The replay animates the matching rack tiles and gap closing. Install `requirements-maijong.txt` first. |

## Where each player puts tiles

The diagram is a top-down schematic from the robot's side. A **discard area**, also called a **river**, holds tiles that player has thrown face up. A **meld area** holds that player's exposed Chi, Pong, or Kong groups. Each seat has both areas, so a camera can assign a visible tile to its owner. The wall is the shared supply of face-down tiles.

```text
                        Seat 2 · opposite
                         [ concealed rack ]
                         [ melds ][ discards ]

 Seat 3 · left   [ rack ][ melds ][ discards ]     [ discards ][ melds ][ rack ]   Seat 1 · right
                                   wall stacks

                         [ discards ][ melds ]
                         [ concealed rack ]
                           Seat 0 · robot

                   Normal turn order: 0 → 1 → 2 → 3 → 0
```

The drawing shows ownership and separation of areas. The scene arranges tiles to fit around the wall, racks, and arms. The [55 cm scene preset](../configs/lack_taiwanese.yaml) sets the physical layout. World coordinates use metres, with the origin at the tabletop centre. In this fixture, seat 0 sits at negative X and seat 1 is on the robot's right at negative Y.

The [angled claim fixture](../demos/upright_claim_flow.py) assigns exact placement targets and projects those targets into camera pixel zones. These are the discard centres used by that fixture with its seed-867 settings:

| Seat | Discard area in the angled claim fixture, in table coordinates |
| --- | --- |
| 0, robot | `(0.036, 0.120)` and `(0.040, 0.066)` |
| 1, right | `y = −0.132`, with `x = 0.011, 0.042, 0.073` |
| 2, opposite | `x = 0.126`, with `y = −0.061, −0.028, 0.005, 0.038` |
| 3, left | `y = 0.150`, with `x = 0.007, 0.037, 0.069, 0.101` |

For example, seat 2's Pong appears in a separate row of face-up tiles at `x = 0.041`. Seat 1's Kong sits at `y = −0.083`. The white-table contact demo uses its own targets. Its opening East stays beside seat 1's rack before the robot claims it, and the robot's White Dragon is carried to about `(0.020, 0.144)`.

For real overhead footage, mark each player's two areas in that recording's pixels. These coordinates depend on the camera and where players leave their tiles. Each rectangle in the zone file has the form `{"seat": 1, "kind": "discard", "box": [left, top, right, bottom]}`. Use measured numeric values and cover all four seats with both `discard` and `meld` zones. The observer counts a tile only if the centre of its detection falls inside exactly one zone.

## How vision recognizes an opponent's Pong

```mermaid
flowchart LR
    A["RGB frame"] --> B["Correct perspective in the angled demo"]
    B --> C["YOLO reads face, box, confidence"]
    C --> D["Assign box centre to a seat and zone"]
    D --> E["Compare public tiles with the saved table state"]
    S["Known pending discard"] --> E
    E --> F["Propose Chi, Pong or Kong from a stable change"]
    F --> G["Accepted confirmation updates seat and phase"]
```

- The angled MuJoCo demo warps the player-view RGB frame to a flat tabletop plane before running YOLO. That makes face-up tiles easier to compare in fixed zones. [Camera pipeline](../demos/upright_claim_flow.py)
- [YOLO](../src/xlerobot_mahjong/yolo.py) returns a tile face such as `6z`, a rectangle, and a confidence score. The [claim observer](../src/xlerobot_mahjong/claim_observation.py) groups those detections by seat and area. It reads visible faces and compares counts across observations. The model output does not identify individual physical copies of the same face.
- The observer starts with an **already confirmed discard** and waits for three matching baseline observations by default. It then looks for that discard to leave its owner's area and a single new legal meld to appear in another seat's area. The same candidate must appear in three successive observations. A hand briefly covering the discard, with no new meld visible, produces no claim.
- For Pong, the new meld contains three copies of the pending face. In the saved angled run, seat 3's `6z` disappeared and three `6z` appeared in seat 2's meld area. The tracker accepted Pong for seat 2 and expected seat 2 to discard. The same run verified seat 2's Chi and seat 1's Kong.
- The claim observer uses images rather than audio. The angled demo uses scripted opponents and invokes the observer around the expected action. The recorded-video mode prints a **proposal** and the seat and phase that would follow if accepted. It takes a replay log as input and leaves that log unchanged.

The robot's upright hand and fresh draw are a separate perception problem. The motion demos already know the fixture's opening hand and tile identities. The upright demo also renders and reads a camera view of its flipped draw. A deployed system still needs to recognize the full initial hand and new draws reliably, associate observations with rack slots, and localize grasp poses. An overhead face-up tile detector alone cannot see tiles hidden in another player's hand.

## How the robot knows when to act

The tracker uses **both** `current_seat` and `phase`. While `awaiting_response` is active, the tracker is waiting for a resolution of the current discard. The robot may evaluate a response, even if a human made the discard. It can draw or discard when the resolved state assigns the corresponding phase to seat 0.

```mermaid
flowchart TD
    A["Current seat draws"] --> B["Current seat discards"]
    A -->|Confirmed self-draw Hu| H["Hand ends"]
    B --> C["Await resolution of this discard"]
    C -->|Everyone passes| D["Next seat becomes current"]
    C -->|Chi or Pong confirmed| E["Claimant discards"]
    C -->|Kong confirmed| F["Claimant draws a replacement"]
    C -->|Hu confirmed| H
    D --> A
    E --> B
    F --> B
    F -->|Hu confirmed where allowed| H
```

For example, seat 1 discards East. Seat 3 claims Pong. That skips seat 2's normal draw and puts seat 3 in `awaiting_discard`. Seat 3 discards, everyone passes, and only then does the tracker set seat 0 to `awaiting_draw`. The camera detects evidence of a claim. The game-state transition decides whose turn it becomes.

If the detector sees nothing conclusive, that alone is insufficient to confirm a pass. The console uses a helper's `pass` or claim confirmation. The fixed demos supply their own pass events. The shuffled rules replay lets mAIjong arbitrate responses. A live system still needs to know when the human claim window closes and which claim wins if multiple players respond.

See the [game rules in the README](testbed-guide.md#game-rules-used-in-the-demos) for the standard Hu shape, legal melds, and replacement-draw rules.

## What the robot remembers and how it uses that information

**Yes, it remembers confirmed discards and exposed melds for the current hand.** The memory is a structured event history in [`game_state.py`](../src/xlerobot_mahjong/game_state.py). It includes the robot's known opening hand, confirmed draws and discards, the source discard and member tiles of each claim, and the turn changes. For an opponent draw, the fact that they drew is recorded with an unknown face.

Each confirmation has an event ID and sequence number. A claim points to the discard it used. After Pong, the original discard is still in event history for replay, and the current snapshot moves that tile out of the discard pile into the claimant's meld. The strategy then counts it once. The robot's own contributed tiles likewise move from its concealed hand to the meld. An identical confirmation with the same ID can be safely retried.

The [strategy](../src/xlerobot_mahjong/practice_strategy.py) uses those counts to estimate which tile faces could improve its hand:

```text
unseen copies of a face = 4 − copies in my concealed hand
                            − copies in all current public discards
                            − copies in all exposed melds
```

If an opponent exposes three Easts and no other East is known, **one East remains unseen**. If another player discards that fourth East, the count becomes zero. If a discard is claimed, its location changes while the known total stays the same for that tile. The contributions from the claimant's hand can increase the total of public copies.

For each possible discard, the policy first prefers the hand closer to Hu, measured by **shanten**. If two discards leave the same shanten and the first leaves six unseen improving tiles while the second leaves three, it prefers the first. For a possible Kong, the policy estimates the outcome of different replacement faces weighted by the unseen copy counts. Unseen tiles may be in the wall or opponents' hands. This is an availability estimate. The current strategy has no opponent hand model, discard danger score, or learned memory across games.

### Try the memory yourself

Start a new log from the repository root:

```bash
mkdir -p outputs
.venv/bin/python -m demos.game_state --interactive --first-seat 1 --log outputs/pong-walkthrough.jsonl
```

Type these lines at the prompt:

```text
draw
discard 1z
pong 3 1z 1z 1z
discard 9s
pass
quit
```

The prompt advances from seat 1 to seat 3 after Pong, then to seat 0 after the final pass. Reconstruct the snapshot from disk:

```bash
.venv/bin/python -m demos.game_state --replay outputs/pong-walkthrough.jsonl
```

The replay should show `current_seat: 0`, `phase: "awaiting_draw"`, an East Pong under `melds[3]`, and seat 3's `9s` under `discards[3]`. The initial discard still appears as a line in the JSONL log. Simulation reports store events in `result.json`. The interactive JSONL mode records one confirmed event per line and creates a fresh file. A separate session starts with a new hand unless you explicitly replay the old log.

To test a filmed claim, make another log and stop after the pending `discard`, before entering `pong` or `pass`. Use a clip that starts with that discard visible, followed by the exposed meld:

```bash
python -m demos.game_state --replay outputs/pending-claim.jsonl \
  --observe-video claim.mp4 --zones zones.json
```

The command uses the optional vision environment. Its JSON output includes the proposed claim, next seat, and next phase if confirmed. The observer expects the other visible discards and melds in the clip to agree with the replay snapshot.

## What changed since the original Mahjong ZIP?

The uploaded ZIP matched the `mahjong` base branch byte for byte. That baseline contains the fixed-slot practice demo. The `game-state-claims` branch introduces both the automatic MVP, including the seed-867 round, and the claims system. The table below covers additions from both parts of the branch.

| Area | Files added since the ZIP | What they provide |
| --- | --- | --- |
| State, strategy, and camera claims | [`game_state.py`](../src/xlerobot_mahjong/game_state.py), [`practice_strategy.py`](../src/xlerobot_mahjong/practice_strategy.py), [`claim_observation.py`](../src/xlerobot_mahjong/claim_observation.py) under `src/xlerobot_mahjong/` | Replayable state, rule-based decisions, and vision evidence for claims. |
| Console and runnable scenes | [`demos/game_state.py`](../demos/game_state.py), [`contact_claim_round.py`](../demos/contact_claim_round.py), [`silent_claim.py`](../demos/silent_claim.py), [`upright_claim_flow.py`](../demos/upright_claim_flow.py) | Manual rehearsal, physical-contact fixture, isolated camera claims, and angled claim observation. |
| Shuffled replay and fixtures | [`random_hand.py`](../demos/random_hand.py), [`lack_replay_layout.py`](../demos/lack_replay_layout.py), [`lack_player_grip.py`](../demos/lack_player_grip.py), [`requirements-maijong.txt`](../requirements-maijong.txt) | Shuffled legal play, table layout for replays, an experimental simulated grip helper, and the pinned rules engine. |
| Tests | [`test_automatic_turn.py`](../tests/test_automatic_turn.py), [`test_game_state.py`](../tests/test_game_state.py), [`test_claim_observation.py`](../tests/test_claim_observation.py) | Verify move confirmation, replay, claim handoffs, and ambiguous detections. |
| Documentation | [This guide](mahjong-system.md) and the [verified claims video](media/mahjong_claims_round.mp4) | Walkthrough and a representative recording. |

The original fixed-slot round in [`left_arm_round.py`](../demos/left_arm_round.py) uses the preset East in **slot 16**. Automatic mode ranks faces, checks which slot the arm can remove and refill, and then moves that tile. Seed 867 demonstrates **slots 9 and 16**. The contact fixture tests a different motion from **slot 15**. Its arm tips White Dragon from the rack, regrips it, and places it in the public discard area. Those three verified positions do not establish reach across the full rack.

Existing files edited since the ZIP include `README.md`, four demo files (`left_arm_round.py`, `playing_turn.py`, `lack_taiwanese.py`, `lack_taiwanese_turn.py`), and four library files (`robot.py`, `scene.py`, `tile_faces.py`, `yolo.py`). Those changes cover automatic play, fixture and opponent-slot bookkeeping, inverse kinematics, scene customization, and tile detection. The [repository layout](testbed-guide.md#repository-layout) shows where to find simulation presets, assets, hardware scripts, and tests.

## What has been verified and what still needs integration?

| Area | Verified in this project | Work remaining for live play |
| --- | --- | --- |
| State and rules | Confirmed Chi, Pong, Kong, replacement draws, pass, and standard Hu in the console and fixtures. The shuffled replay exercises a broader rules engine. | Connect live draw, discard, pass and claim confirmation. Handle contested or simultaneous calls and additional cases such as concealed and added Kong in the live tracker. |
| Vision | Face-up claims in controlled, calibrated simulation. Recorded overhead clips can be reviewed with calibrated zones and a matching replay log. | Test on real footage with hands, arms, piles, and poor visibility. Detect the initial hand and live draws and discards. Recover the baseline if observations disagree. |
| Arm movement | Contact-verified robot Pong, tested slot discards and refills, direct lower-wall pickup, and Hu reveal in MuJoCo. | Validate reach across the full rack, full robot Chi and Kong, and recovery from slipping or blocked tiles. Use the [hardware guide](../hardware/README.md) for supervised component tests. |
| End-to-end play | Fixed practice hands complete through Hu, and shuffled games complete in the rules replay. | Connect the live cameras, tracker, and real arms in one loop, and confirm real motion outcomes before changing the game state. |
