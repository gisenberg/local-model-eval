# A* Pathfinding Implementation

## `astar.py`

```python
"""A* pathfinding on a weighted 2D grid (4-directional, Manhattan heuristic)."""

import heapq
from typing import Dict, List, Optional, Tuple

# 4-directional moves: up, down, left, right
DIRECTIONS: List[Tuple[int, int]] = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class AStarGrid:
    """Grid-based A* pathfinder.

    Grid values represent the cost to *enter* a cell:
        0        -> impassable wall
        positive -> movement cost (must be >= 1)
    """

    def __init__(self, grid: List[List[int]]) -> None:
        """Store the grid and precompute its dimensions."""
        self.grid: List[List[int]] = grid
        self.rows: int = len(grid)
        self.cols: int = len(grid[0]) if self.rows > 0 else 0

    def _in_bounds(self, row: int, col: int) -> bool:
        """Return True if (row, col) lies inside the grid."""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _heuristic(self, row: int, col: int, end: Tuple[int, int]) -> int:
        """Manhattan distance to the goal.

        Admissible because every move costs at least 1, so the true
        remaining cost is always >= the Manhattan distance.
        """
        return abs(row - end[0]) + abs(col - end[1])

    def find_path(
        self, start: Tuple[int, int], end: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """Compute the minimum-cost path from `start` to `end`, inclusive.

        Returns:
            A list of (row, col) coordinates from start to end, or None
            if no path exists.

        Raises:
            ValueError: if `start` or `end` is outside the grid.

        Notes:
            Total path cost is the sum of the grid values of every
            *entered* cell — the start cell's cost is not counted.
        """
        sr, sc = start
        er, ec = end

        # 1) Bounds checks (invalid input → ValueError).
        if not self._in_bounds(sr, sc):
            raise ValueError(f"Start coordinate {start} is out of bounds")
        if not self._in_bounds(er, ec):
            raise ValueError(f"End coordinate {end} is out of bounds")

        # 2) Wall endpoints → no path.
        if self.grid[sr][sc] == 0 or self.grid[er][ec] == 0:
            return None

        # 3) Trivial case.
        if start == end:
            return [start]

        # Open set stored as (f_score, g_score, row, col) min-heap.
        open_heap: List[Tuple[int, int, int, int]] = [
            (self._heuristic(sr, sc, end), 0, sr, sc)
        ]
        heapq.heapify(open_heap)

        g_score: Dict[Tuple[int, int], int] = {start: 0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed: set = set()

        while open_heap:
            _, g, row, col = heapq.heappop(open_heap)
            node = (row, col)

            # Skip stale heap entries and already-expanded nodes.
            if node in closed:
                continue
            if g != g_score.get(node):
                continue

            closed.add(node)

            # Goal reached — reconstruct the path.
            if node == end:
                path = [end]
                cur = end
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path

            # Expand 4-directional neighbors.
            for dr, dc in DIRECTIONS:
                nr, nc = row + dr, col + dc
                if not self._in_bounds(nr, nc):
                    continue
                cell_cost = self.grid[nr][nc]
                if cell_cost == 0:
                    continue
                neighbor = (nr, nc)
                if neighbor in closed:
                    continue

                tentative_g = g + cell_cost
                if tentative_g < g_score.get(neighbor, float("inf")):
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = node
                    f_score = tentative_g + self._heuristic(nr, nc, end)
                    heapq.heappush(open_heap, (f_score, tentative_g, nr, nc))

        return None
```

## `test_astar.py`

```python
"""Pytest suite for AStarGrid."""

import pytest

from astar import AStarGrid


def path_cost(grid, path):
    """Total cost = sum of costs of all cells entered (start excluded)."""
    return sum(grid[r][c] for r, c in path[1:])


def assert_valid_path(grid, path, start, end):
    """Check endpoints, adjacency, and that no cell on the path is a wall."""
    assert path is not None
    assert path[0] == start
    assert path[-1] == end
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1  # 4-directional step
    for r, c in path:
        assert grid[r][c] > 0


# 1) Simple path on a uniform grid — Manhattan lower bound 4, cost 4.
def test_simple_path_uniform_grid():
    grid = [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (2, 2))

    assert_valid_path(grid, path, (0, 0), (2, 2))
    assert path_cost(grid, path) == 4  # optimal


# 2) Path routed around a central obstacle.
def test_path_around_obstacle():
    grid = [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (2, 2))

    assert_valid_path(grid, path, (0, 0), (2, 2))
    assert (1, 1) not in path
    assert path_cost(grid, path) == 4  # still 4 steps, no detour needed


# 3) Weighted grid — a longer route through cheap cells beats a short
#    route through an expensive cell.
def test_weighted_grid_prefers_low_cost_cells():
    grid = [
        [1, 5, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (0, 2))

    assert_valid_path(grid, path, (0, 0), (0, 2))
    # Direct route via (0,1) costs 5 + 1 = 6.
    # Detour via row 1 costs 1 + 1 + 1 + 1 = 4 (optimal).
    assert (0, 1) not in path
    assert path_cost(grid, path) == 4


# 4) No path exists (start is isolated by walls).
def test_no_path_exists():
    grid = [
        [1, 0, 1],
        [0, 0, 0],
        [1, 0, 1],
    ]
    astar = AStarGrid(grid)
    assert astar.find_path((0, 0), (2, 2)) is None


# 5) start == end returns a single-cell path.
def test_start_equals_end():
    grid = [
        [1, 1],
        [1, 1],
    ]
    astar = AStarGrid(grid)
    assert astar.find_path((0, 0), (0, 0)) == [(0, 0)]


# 6) Invalid coordinates raise ValueError; wall endpoints return None.
def test_invalid_and_wall_endpoints():
    grid = [
        [1, 1, 0],
        [1, 1, 0],
        [0, 0, 0],
    ]
    astar = AStarGrid(grid)

    # Out of bounds → ValueError.
    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (0, 0))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (3, 0))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (0, 5))

    # Wall endpoint → None (no search performed).
    assert astar.find_path((0, 2), (1, 1)) is None  # start is a wall
    assert astar.find_path((1, 1), (0, 2)) is None  # end is a wall
```

Run with:

```bash
pytest test_astar.py -v
```

## Design notes

- **Cost model:** grid values are the cost to *enter* a cell, so the path's total cost is the sum of `grid[r][c]` for every cell after `start`. This is what A*'s `g` value accumulates via `tentative_g = g + grid[nr][nc]`.
- **Admissibility:** since walls can't be entered and every enterable cell costs `>= 1`, Manhattan distance `|Δr| + |Δc|` is a valid lower bound on the remaining cost — A* therefore returns an optimal path.
- **Heap entries & staleness:** the heap stores `(f, g, r, c)`. A node may be pushed multiple times as its best-known `g` improves; stale entries are discarded on pop via the `g != g_score[node]` guard, and already-expanded nodes are skipped via the `closed` set (safe because Manhattan distance is a consistent heuristic).
- **Edge cases:** bounds are validated *before* wall checks so invalid coords raise `ValueError` rather than silently returning `None`; `start == end` short-circuits after the wall check so a walled start still returns `None`.