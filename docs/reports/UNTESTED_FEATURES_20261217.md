# Features not yet tested on the real table (17 December 2026)

Built in the three Claude chats ("game following", "Dual-arm HU movement readiness", "HuBot dual-arm Mahjong manipulation primitives"). "Tested" means a real run with a log in /mnt/hdd/mahjongbot/grasp_runs/ or a live dashboard session. Simulation, fake motor servers and mock pages do not count here.

Facts this list is based on:
1. The last real arm run was at 01:16 on 17 December. The new speeds for both arms were saved at 02:16 (servo cap 360, acceleration 6, streaming 200 counts/s and 600 counts/s², travel 150, descend 20). Nothing has moved at these speeds yet.
2. No live session has a game record (turn.json), so `--auto-turns` has never followed a real hand.
3. Every powered run below needs the operator's go for that run. Restart the dashboard first so it loads the newest code.

## A. First, because everything else depends on it

| # | Feature | Chat | Status | Suggested first test |
| --- | --- | --- | --- | --- |
| A1 | New speeds for both arms (200/600, cap 360) | HU readiness | Saved, never run | Air sweep (left) and one air run on the right, watch the lag numbers |
| A2 | Travel as one motion (`Grasp.travel`) inside a normal pick | HU readiness | Only in air sweeps | One right wall pick with a destination |
| A3 | One carry plan checked before the grip (fix after run 221534), release up to 6 mm higher | Game following | Code and replay only | The same right W03 top pick that failed at 22:15 |
| A4 | Right arm straight line glide pick | Game following | Glided once, then gave up after the grip (before the fix) | Same run as A3 |

## B. Game following (this chat)

| # | Feature | Status | Suggested first test |
| --- | --- | --- | --- |
| B1 | `--auto-turns`: draws, discards and who discarded, saved automatically | Recorded frames and simulation only | One slow hand with the arms parked, filmed on a phone, compared with the Recorded list |
| B2 | Claim questions: N key, claim buttons, "Which tiles did they show", "Take the answers back" | Mock page only | Same hand, call at least one Pong and one Chi |
| B3 | HuBot's own Chi, Pong, Kong and Hu decision from the engine | Simulation only | Same hand, arrange a discard HuBot can Pong |
| B4 | Popups, chime and voice for calls and for HuBot's moves | Headless browser only, sound never heard | Press Test on the real page (click the page once first) |
| B5 | Helper instructions (rack place, discard cell, meld cells) carried out by hand | Never | Follow the spoken words for one HuBot draw and one discard |
| B6 | Hidden HuBot cells DH09 to DH16 (operator confirms) | Simulation only | Put one HuBot discard on DH09 |
| B7 | "Type a tile", "Give up this hand", "Next hand" buttons | HTTP and mock page only | Use each once in the test hand |
| B8 | Far wall W13 to W28 read by depth | No recording with tiles there | Build the far wall and draw from it |
| B9 | "Fill in the pick form" from the game panel to the pick tab, then a real pick | Form fill tested on a mock page, never followed by a pick | After B1 works, one HuBot draw done by the arm |
| B10 | Disk use of a long session (about 4 GB per hand plus about 3 GB rolling) | Estimate | Check the size of /mnt/hdd/mahjongbot/live after the test hand |

## C. Hu reveal and two arms (Dual-arm HU movement readiness)

| # | Feature | Status | Suggested first test |
| --- | --- | --- | --- |
| C1 | Real hu push at 25 mm with the sag trim and measured tile positions | Dry runs and air sweeps only. The last real push (20:14 on 16 December) stopped at H05, before these fixes | Push one tile, then the whole row |
| C2 | Whole hu push in one go after one press | Never with contact | After C1 with one tile |
| C3 | Right arm hu push (H07 to H12) | Dry run only (22:43) | After C1 on the left |
| C4 | Park sequence (right parks, left pushes, left parks, right pushes) | Simulation only | After C1 and C3 |
| C5 | Fast sweep push with contact | No button yet, contact check question still open | Needs your decision first |
| C6 | Contact descents in one motion (job 527) | Simulation only | After A1 |
| C7 | `--two-arm-coordinator` start flag (path check against the other arm, a stop on one arm stops both) | Fake motor client only | Restart with the flag, run single picks, press STOP during one |
| C8 | Two arms moving at the same time (turn 133 s, hu 462 s in simulation) | Simulation only | Entry tests in MAHJONG_DUAL_ARM_ARCHITECTURE.md section 6.4 first |

## D. Manipulation primitives (HuBot dual-arm Mahjong manipulation primitives)

| # | Feature | Status | Suggested first test |
| --- | --- | --- | --- |
| D1 | "Take a tile" tab: push a hand tile over and pick it up flat (left arm, H05 to H17) | Fake motor server and mock page only | Test T1 in MAHJONG_MANIPULATION_READINESS.md: push dry run, push, pick dry run, pick |
| D2 | Website flip on the left arm | Stopped during the carry (run 202150). No full real website flip yet | Test B: 3 flips, face read at 0.8 or more |
| D3 | Right arm wall tile to the shared spot B | Never at the new spot | Test A: 3 of 3 within 8 mm |
| D4 | Flip at F, then one push onto DH01 | One tile push not built yet | Test G1, after the software |
| D5 | Face reading of a flipped tile by YOLO | Never measured | Part of D2 |
| D6 | Left arm lower wall pickup | Never on this layout | One W39 or W40 lower pick |
| D7 | Front and back pinch, insertion at 25 mm pitch (`hand_move`) | No button, fake server only | MuJoCo contact test S first, then C0 |
| D8 | Camera check after a move (discard cell, hand row, neighbour shift) | Not built | Software first |

## E. Already tested on the real arms (for reference)

1. Right wall pick and place (W02 lower, 141706), right upper grip (W03 top, 221534, until the carry check).
2. Left wall pick to the discard area from the website (W39 top, 20:05 on 16 December).
3. Calibration sweeps and installed models for both arms.
4. Left air sweep at 150/300 (003900), default position held with torque between runs (many runs since 23:58).
5. Hu push dry runs on both arms, ten real pushes in run 212029 (before the 25 mm change).
6. Motion profile activation and the speed save through the website.

## Suggested order

1. A1, then A2 to A4 together in one right pick.
2. B4 (no arm, just the page), then B1 to B7 in one slow hand with the arms parked.
3. C1, then C2 and C3.
4. D3 and D2, then D1.
5. C7, and only after that C8.
