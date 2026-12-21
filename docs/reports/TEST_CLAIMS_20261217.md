# Testing Chi, Pong, Kong and Hu (17 December 2026)

No arm moves in these tests. Keep both arms parked at their default position. A person does HuBot's moves by hand from the popup.

## 0. Without the table (2 minutes)

1. Start the dashboard with the command in command.txt (it has `--auto-turns`).
2. Click once anywhere on the page, so the browser allows sound.
3. In "Follow the game" press **Test**. You should see and hear Chi, Pong, Kong, Hu and one HuBot instruction.

## 1. Staged hands where HuBot calls

HuBot calls only when its engine scores the call better than passing, so a random hand may never call. These hands were checked with the engine offline. Put the 16 tiles standing in HuBot's rack in this order, H01 first. No flowers in the rack.

| Test | HuBot's rack H01 to H16 | First player and discard | HuBot should |
| --- | --- | --- | --- |
| Pong | 1p 2s 2z 3m 3p 3s 3s 4p 5m 5p 6z 7m 8m 9m 9p 9p | Far discards 3s | Pong 3s 3s 3s |
| Chi | 1p 1s 3p 3z 4p 5m 5s 5z 6m 7m 7m 7p 8m 8m 8p 9m | Left discards 2p | Chi 1p 2p 3p |
| Kong | 1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7z 7z 7z | Far discards 7z | Kong 7z 7z 7z 7z |
| Hu | 1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 2p 3p 7s 8s 5z 5z | Far discards 9s | Hu |

(1z East, 2z South, 3z West, 4z North, 5z red, 6z green, 7z white.)

Steps for each row:

1. Build the walls, put HuBot's rack as above, keep every discard cell empty. The discarder must hold the tile they will discard.
2. In "Follow the game" choose the first player from the table, tiles left 64, press **Start the hand**.
3. The first player draws the next wall tile (the page says which, W01 upper first) and discards the tile from the table onto the first free cell of their own row (DF01 for Far, DL01 for Left).
4. Expected: the "Pong!" (or Chi, Kong, Hu) popup for HuBot with the chime and voice.
5. The page asks the others. Press **N** (no other player claimed).
6. Pong, Chi, Kong: a blue popup reads HuBot's move, for example "Take 3s from DF01. Take 3s 3s from the rack at H07 H08. Put all 3 face up on M11 to M13". A person does exactly that. When the camera sees the rack change, the Recorded list shows "HuBot's Pong 3s 3s 3s".
7. Kong only: then take the replacement from the end of the wall (W40) as the popup says, and put it in the free rack place.
8. Then HuBot's discard popup appears ("Take X from the rack at H.. Put it face up on DH01"). Do it, and the turn passes to Right.
9. Hu: press **HuBot wins, hand checked**. The Hu popup shows and the hand ends.

Also try a discard HuBot may take but should not, for example Far discards 5z with HuBot holding 5z 5z in the rack 1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 3s 4s 6s 7s 5z 5z. Expected: no big popup, a small notice top right "HuBot could Pong 5z 5z 5z, but passes", and the same line next to HuBot in the panel.

Pass when: the popup and voice came at the right moment, the Recorded list has the call with the right tiles, and the next player is right.

## 2. Human calls

The camera cannot hear a call, so the operator presses it. Any hand works.

1. **Pong:** Right discards a tile. Far says "Pong". Press Far's **Pong**. Far takes the tile from the cell, lays out the three, then discards on DF. Expected: "Pong!" popup for Far and "Far's Pong ..." in Recorded.
2. **Chi:** only the next player after the discarder may Chi (Right then Far, Far then Left, Left then HuBot, HuBot then Right). For example Right discards 4m, Far says "Chi". Press Far's **Chi** (if several groups fit, the button names the tiles). Far takes the tile, shows the run, discards.
3. **Kong:** with today's rule the claimer must not be the next player after the discarder. For example Right discards, Left says "Kong". Press Left's **Kong**. Left takes the tile, shows four, takes a replacement from the end of the wall, then discards.
4. **Hu:** press the player's **Hu** and confirm that you checked the hand. Expected: red "Hu!" popup.
5. **Mistakes:** press **Take the answers back** after a wrong button. Check that nothing wrong is recorded.

Also try once: a player who discards before the claim was answered. The page must ask, not record a pass.

## Known limits

1. A human Kong from the very next player is not offered (rule in claim_review.window). In Taiwanese rules any player may Kong a discard.
2. Human melds are not checked by the camera. The operator confirms them.
3. These are the first real tests. Write down any wrong popup or wrong record with the time, so it can be found in the session folder.
