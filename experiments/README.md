# Experiment archive

One time analysis scripts from the project, kept as they were. They are here to show how our measurements were made. They contain paths of the lab computer and need recorded frames that are not in this repository, so **they do not run on a fresh clone**. Nothing in the robot program depends on them.

| Folder | What was studied |
| --- | --- |
| `perception_study/` | MoGe-2 against the D435i for tile heights, SAM 3 outlines, and how to fuse them. The `.txt` files are the results, `jobs/` has the queue scripts |
| `calibration_study/` | Early joint fits, marker checks and wall slot models |
| `overhead_study/` | Causes of the overhead position and height errors |
| `speed_study/` | Where the time goes in one pick, and predicted gains |
| `runs.jsonl` | Record of planned simulation runs |
