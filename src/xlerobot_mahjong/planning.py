"""Small robot-independent sequential task coordinator."""

import numpy as np


class TileSelectionError(ValueError):
    """The requested face has no observed, eligible, reachable instance."""


class TaskCoordinator:
    def __init__(self, backends):
        self.backends = backends

    def assign(self, tile):
        side = "left" if tile.position[1] < 0 else "right"
        if side not in self.backends:
            raise ValueError("No arm serves this lane")
        return side

    def execute(self, tile, target, side=None):
        assigned = self.assign(tile)
        if side is not None and side != assigned:
            raise ValueError("Requested arm conflicts with lane allocation")
        if (assigned == "left" and target[1] > -0.04) or (
            assigned == "right" and target[1] < 0.04
        ):
            raise ValueError("Target violates the separated arm workspaces")
        return self.backends[assigned].pick_place(tile, np.asarray(target))

    def select_tile(self, observations, requested_type, target, side=None, excluded=()):
        matches = sorted(
            (
                t
                for t in observations
                if t.tile_type == requested_type and t.identity not in excluded
            ),
            key=lambda tile: tile.identity,
        )
        if not matches:
            raise TileSelectionError(
                f"Requested tile {requested_type} was not observed"
            )
        for tile in matches:
            try:
                assigned = self.assign(tile)
            except ValueError:
                continue
            if side is not None and assigned != side:
                continue
            if (assigned == "left" and target[1] > -0.04) or (
                assigned == "right" and target[1] < 0.04
            ):
                continue
            if self.backends[assigned].can_pick_place(tile, np.asarray(target)):
                return tile, assigned
        raise TileSelectionError(
            f"No reachable {requested_type} in the requested arm workspace"
        )

    def select_and_execute(
        self, observations, requested_type, target, side=None, excluded=()
    ):
        tile, assigned = self.select_tile(
            observations, requested_type, target, side, excluded
        )
        result = self.execute(tile, target, assigned)
        return {
            **result,
            "requested_type": requested_type,
            "selected_type": tile.tile_type,
        }
