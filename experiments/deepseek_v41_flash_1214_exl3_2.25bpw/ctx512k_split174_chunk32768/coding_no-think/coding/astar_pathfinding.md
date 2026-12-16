```python
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

Coord = Tuple[int, int]


class AStarGrid:
    """A* pathfinding on a weighted 2D grid with 4-directional movement."""

    def __init__(self, grid: List[List[int]]) -> None:
        """Initialize the grid. Values are movement costs; 0 means impassable."""
        if not grid or not grid[0]:
            raise ValueError("Grid must be non-empty")
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        for row in grid:
            if len(row) != self.cols:
                raise ValueError("Grid rows must have equal length")

    def _in_bounds(self, r: int, c: int) -> bool:
        """Return True if (r, c) lies within the grid."""
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _passable(self, r: int, c: int) -> bool:
        """Return True if the cell is not a wall (cost > 0)."""
        return self.grid[r][c] > 0

    def _heuristic(self, a: Coord, b: Coord) -> int:
        """Manhattan distance heuristic between two coordinates."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, r: int, c: int) -> List[Coord]:
        """Return passable 4-directional neighbors of (r, c)."""
        result: List[Coord] = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if self._in_bounds(nr, nc) and self._passable(nr, nc):
                result.append((nr, nc))
        return result

    def find_path(self, start: Coord, end: Coord) -> Optional[List[Coord]]:
        """Find the minimum-cost path from start to end (inclusive).

        Returns None if no path exists. Raises ValueError if start or end is
        out of bounds. Returns [start] if start == end. Returns None if start
        or end is a wall.
        """
        if not self._in_bounds(*start) or not self._in_bounds(*end):
            raise ValueError("Start or end coordinate is out of bounds")

        if start == end:
            return [start] if self._passable(*start) else None

        if not self._passable(*start) or not self._passable(*end):
            return None

        # g_score: cost from start to node
        g_score: Dict[Coord, int] = {start: 0}
        # came_from: predecessor of each node on the best known path
        came_from: Dict[Coord, Coord] = {}

        # Open set as a min-heap of (f_score, tie_breaker, coord)
        # tie_breaker keeps heap comparisons deterministic when f_scores tie.
        counter = 0
        open_heap: List[Tuple[int, int, Coord]] = [
            (self._heuristic(start, end), counter, start)
        ]
        closed: set[Coord] = set()

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)

            if current == end:
                # Reconstruct path
                path: List[Coord] = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            for neighbor in self._neighbors(*current):
                if neighbor in closed:
                    continue
                tentative_g = g_score[current] + self.grid[neighbor[0]][neighbor[1]]
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current
                    f = tentative_g + self._heuristic(neighbor, end)
                    counter += 1
                    heapq.heappush(open_heap, (f, counter, neighbor))

        return None
```

```python
import pytest
from astar_grid import AStarGrid


def path_cost(grid, path):
    """Total cost of entering every cell in path except the start cell."""
    return sum(grid[r][c] for r, c in path[1:])


def test_simple_path_uniform_grid():
    grid = [[1] * 5 for _ in range(5)]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (4, 4))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (4, 4)
    # 4-directional Manhattan path length is 8 moves
    assert len(path) == 9
    # Every step must be adjacent (no diagonals)
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
    assert path_cost(grid, path) == 8


def test_path_around_obstacles():
    grid = [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 0, 1],
        [1, 0, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (4, 4))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (4, 4)
    # No cell in path may be a wall
    for r, c in path:
        assert grid[r][c] > 0
    # Adjacency check
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
    # Optimal cost: must go around the obstacle block
    assert path_cost(grid, path) == 8


def test_weighted_grid_prefers_low_cost():
    # Direct route through expensive cells vs. detour through cheap cells
    grid = [
        [1, 1, 1, 1, 1],
        [1, 9, 9, 9, 1],
        [1, 1, 1, 1, 1],
        [1, 9, 9, 9, 1],
        [1, 1, 1, 1, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (4, 4))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (4, 4)
    # Optimal path should avoid the 9-cost cells entirely
    for r, c in path:
        assert grid[r][c] == 1
    # Cost of a pure 1-cost path of length 8 moves
    assert path_cost(grid, path) == 8


def test_no_path_exists():
    grid = [
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
    ]
    astar = AStarGrid(grid)
    assert astar.find_path((0, 0), (0, 4)) is None


def test_start_equals_end():
    grid = [[1, 1], [1, 1]]
    astar = AStarGrid(grid)
    assert astar.find_path((1, 1), (1, 1)) == [(1, 1)]


def test_invalid_coordinates():
    grid = [[1, 1], [1, 1]]
    astar = AStarGrid(grid)
    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (1, 1))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (2, 0))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (0, 5))
```

Notes on the implementation:

- **Optimality**: A* with an admissible heuristic (Manhattan distance on a grid where every step costs ≥ 1) guarantees the first time `end` is popped from the open heap, its `g_score` is optimal. The `closed` set prevents re-expansion of settled nodes.
- **Tie-breaking**: A monotonically increasing counter is included in heap entries so that equal `f_score` values don't cause `heapq` to compare tuples containing coordinates (which would still work, but the counter makes ordering deterministic and avoids unnecessary comparisons).
- **Edge cases**: `start == end` returns `[start]` (or `None` if that cell is a wall); out-of-bounds raises `ValueError`; wall start/end returns `None`.
- **Cost accounting**: The cost of entering the start cell is not counted (standard convention); every subsequent cell's cost is added. The tests assert this convention explicitly.