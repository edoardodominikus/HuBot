# Normal Mahjong table placement

A Mahjong game is arranged around four players. The main physical regions are the draw walls, concealed hands, discards and exposed melds. Flowers and seasons have their own exposed area when the ruleset uses them. Layout details depend on the variant and house rules.

## Research and variant differences

The [World Riichi Championship rules, sections 7 and 8](https://www.worldriichi.org/s/WRC_Rules_2022_20220708_site.pdf) specify four walls of 17 stacks, each two tiles high. That accounts for 136 tiles. The dealer starts with 14 tiles and the other players with 13. Concealed hands stand upright facing their owner. Discards are face up in front of their owner in rows of six. Called groups and concealed quads are shown to the player's right, with tile rotation encoding the source of a claim. The final seven stacks are a 14 tile dead wall. The wall is broken before dealing, so four complete walls and four dealt hands cannot coexist using one set.

[Taiwanese Mahjong overview](https://mahjong.wikidot.com/rules:taiwanese-overview) and the [Mahjong Orchid Taiwanese rules](https://mahjongorchid.com/en/rules/) describe 144 tiles, including eight flowers and seasons. Each side initially has 18 stacks, two tiles high. Ordinary hands have 16 tiles, and the dealer initially has 17. Flowers are revealed and replaced. Exact reserve and discard conventions depend on the chosen rules. Rows of six are a Riichi convention and should not be presented as a universal Taiwanese rule.

The [Chinese Official rules overview](https://www.mahjongtime.com/chinese-official-mahjong-rules.html) also describes suits, winds, dragons and flowers. Its introductory tile count explanation contains an inconsistency, so this project's inventory is calculated explicitly as 34 ordinary types times four copies, plus eight unique flowers and seasons. This gives 136 or 144 physical tiles. Taiwanese 16 tile hands and Chinese or Riichi 13 tile hands must not be conflated.

## Implemented fixtures

`demos.table_layout` now generates full physical table fixtures for Taiwanese and Riichi layouts. Each tile has an independent free joint. No tile is welded, and all fixtures are stepped under gravity before screenshots are saved.

1. `walls` contains the full set in four face down walls, two tiles high.
2. `dealt` places upright hands on the player edges and removes the corresponding number of physical tiles from the walls. The dealer has the extra tile. Flowers remain in the wall in this selected initial fixture, avoiding an unimplemented replacement sequence.
3. `playing` is an illustrative snapshot showing upright hands, remaining walls, face up discards and an exposed pong. The Taiwanese fixture additionally shows eight exposed flower and season tiles. The dealer's concealed count is reduced by three to account for the exposed pong. Every identity and copy count is conserved.

These are reproducible geometric fixtures, not histories produced by a rules engine. There is no dice based dealing procedure, claim validation, scoring or dead wall boundary annotation. The tidy discard grids in the Taiwanese fixture are an explicit robotics layout choice. They are not a claimed universal placement rule. The snapshot is not certified as a legal sequence of game actions.

The tile images are procedural, schematic suit faces with small identity labels. They include 42 ordinary and bonus tile identities. They are not photographs and are not evidence that the downloaded detector recognizes these images. In particular, the 1 Bamboo is drawn schematically as a stick, rather than the bird found on many physical sets.

## Coordinates and cameras

In the diagram convention, East sits at the bottom, South at the right, West at the top and North at the left. These are seat wind labels, not compass directions in the room. Each region is defined in a player local frame and rotated about the world Z axis. Tile poses use metres and scalar first quaternions.

`configs/table_layout.yaml` defines the chosen 0.90 × 0.90 m table, wall radius, hand radius and spacing. These are project design dimensions, not standardized Mahjong table dimensions. Tiles use the measured real set size, 22 × 30 × 14 mm, with face textures scanned from the real tiles (`assets/textures/mahjong_scanned`). Walls use face down poses, hands use upright poses, and discards, melds and flowers use face up poses.

The overhead camera shows the spatial layout. A low `player` camera faces the East hand so its tile faces are visible. An overhead detector cannot identify the concealed faces of upright tiles. The full table scene is deliberately separate from the compact arm manipulation scene. Reachability and gripping across this full table have not been validated, and neither arm is included in these fixtures.

For a practical robot demonstration, the next manipulation scene should use one player's reachable sector: a hand, a draw tile location, a discard location and a nearby short wall segment. Keep normal tile dimensions and verify every target by IK. Do not shrink tiles to make a full table appear reachable.

## Run

```bash
gpu-status
tspgpu -L mahjong-table bash jobs/demo.sh table_layout --variant taiwanese --stage playing --headless
```

Use `--variant riichi` for the Japanese fixture, and `--stage walls` or `--stage dealt` for the other phases. Images and measured settling results are written to `outputs/table_layouts/VARIANT_STAGE`. The image names are `overhead.png`, `front.png` and `player.png`.

## Downloaded detector

`assets/models/mahjong-yolo11s/yolo11s_best.pt` is the requested pretrained checkpoint from [nikmomo/Mahjong-YOLO](https://github.com/nikmomo/Mahjong-YOLO). It is pinned to revision `28ffceed232ad95fd019c47a6c51ae7c78791a0e`. Its size is 19,210,010 bytes. SHA256 is `1b755721c3b581fe550d9568c85a6c5cf12558c6232453943b73dc669eafd6fd`.

A manifest and upstream README and license are stored alongside it. `scripts/download_mahjong_model.py` reproduces this exact download and checks its checksum. Only the ZIP container structure and checksum have been checked. The checkpoint has not been deserialized, loaded or run. No training or inference job was submitted for it. Simulation dependencies were not expanded to include Torch or Ultralytics.

## Verification on November 7, 2026

Job 28 passed all 21 tests and rendered all six variant and stage combinations from three camera views. Tests check exact inventory conservation, initial non-overlap, hand counts, retained orientation, table bounds and settling. Maximum centre displacement during the three second settling run was 0.482 mm. Maximum generalized speed across the fixtures was below 0.00042. Linear velocity coordinates use metres per second and angular coordinates use radians per second, so this mixed maximum is only a numerical rest check.

Dense walls showed artificial upper tile rotations at a 2 ms timestep, even when solver iterations were increased. The full table fixtures therefore use a 1 ms timestep. The original arm demonstrations retain their 2 ms configuration and passed regression tests. Model weights were downloaded but no detector inference was run.
