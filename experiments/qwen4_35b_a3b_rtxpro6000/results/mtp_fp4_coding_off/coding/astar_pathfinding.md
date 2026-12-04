```python
import heapq
from typing import List, Tuple, Optional


class AStarGrid:
    """A* pathfinding on a weighted 2D grid with 4-directional movement."""

    def __init__(self, grid: List[List[int]]):
        """Initialize the grid. 0 = wall, positive int = cost to enter."""
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if self.rows else 0

    def _manhattan(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        """Manhattan distance heuristic between two cells."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _in_bounds(self, r: int, c: int) -> bool:
        """Check whether (r, c) is inside the grid."""
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _validate(self, pos: Tuple[int, int]) -> None:
        """Raise ValueError if pos is out of bounds."""
        if not self._in_bounds(*pos):
            raise ValueError(f"Coordinate {pos} is out of bounds")

    def find_path(
        self, start: Tuple[int, int], end: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """Return the lowest-cost path from start to end (inclusive), or None."""
        self._validate(start)
        self._validate(end)

        # Edge case: start == end
        if start == end:
            return [start]

        # Edge case: start or end is a wall
        if self.grid[start[0]][start[1]] == 0 or self.grid[end[0]][end[1]] == 0:
            return None

        # g_score: cost to reach a cell from start
        g_score: dict[Tuple[int, int], int] = {start: 0}
        # came_from: predecessor for path reconstruction
        came_from: dict[Tuple[int, int], Tuple[int, int]] = {}

        # Open set entries: (f_score, counter, cell)
        counter = 0
        open_set: list[tuple[int, int, Tuple[int, int]]] = [
            (self._manhattan(start, end), counter, start)
        ]
        closed_set: set[Tuple[int, int]] = set()

        while open_set:
            _, _, current = heapq.heappop(open_set)

            if current == end:
                return self._reconstruct(came_from, start, end)

            if current in closed_set:
                continue
            closed_set.add(current)

            cr, cc = current
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                neighbor = (nr, nc)

                if not self._in_bounds(nr, nc):
                    continue
                if self.grid[nr][nc] == 0:
                    continue
                if neighbor in closed_set:
                    continue

                tentative_g = g_score[current] + self.grid[nr][nc]

                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self._manhattan(neighbor, end)
                    counter += 1
                    heapq.heappush(open_set, (f, counter, neighbor))

        return None

    @staticmethod
    def _reconstruct(
        came_from: dict[Tuple[int, int], Tuple[int, int]],
        start: Tuple[int, int],
        end: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Rebuild the path from came_from map."""
        path: List[Tuple[int, int]] = []
        node = end
        while node != start:
            path.append(node)
            node = came_from[node]
        path.append(start)
        path.reverse()
        return path


def _path_cost(grid: List[List[int]], path: List[Tuple[int, int]]) -> int:
    """Compute total movement cost of a path (sum of entered-cell costs, excluding start)."""
    cost = 0
    for i in range(1, len(path)):
        r, c = path[i]
        cost += grid[r][c]
    return cost


def _is_valid_path(
    grid: List[List[int]],
    path: List[Tuple[int, int]],
    start: Tuple[int, int],
    end: Tuple[int, int],
) -> bool:
    """Check that path is contiguous, in-bounds, avoids walls, and connects start→end."""
    if not path:
        return False
    if path[0] != start or path[-1] != end:
        return False
    for i in range(len(path)):
        r, c = path[i]
        if not (0 <= r < len(grid) and 0 <= c < len(grid[0])):
            return False
        if grid[r][c] == 0:
            return False
        if i > 0:
            pr, pc = path[i - 1]
            if abs(pr - r) + abs(pc - c) != 1:
                return False
    return True


# ──────────────────────────── pytest tests ────────────────────────────

import pytest


class TestAStarGrid:
    """Six tests covering the required scenarios."""

    def test_simple_path_uniform_grid(self) -> None:
        """Simple path on a uniform grid — straight line, optimal cost."""
        grid = [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ]
        astar = AStarGrid(grid)
        path = astar.find_path((0, 0), (2, 2))

        assert path is not None
        assert _is_valid_path(grid, path, (0, 0), (2, 2))
        # Optimal: 4 moves × cost 1 = 4
        assert _path_cost(grid, path) == 4

    def test_path_around_obstacles(self) -> None:
        """Path must navigate around a wall blocking the direct route."""
        grid = [
            [1, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
        ]
        astar = AStarGrid(grid)
        path = astar.find_path((0, 0), (0, 2))

        assert path is not None
        assert _is_valid_path(grid, path, (0, 0), (0, 2))
        # Must go down, across, up: 4 moves × cost 1 = 4
        assert _path_cost(grid, path) == 4

    def test_weighted_grid_prefers_lower_cost(self) -> None:
        """A* should choose the cheaper detour over the direct high-cost route."""
        #   0   1   2
        # 0[1, 99, 1]
        # 1[ 1,  1, 1]
        # 2[ 1,  1, 1]
        grid = [
            [1, 99, 1],
            [1, 1, 1],
            [1, 1, 1],
        ]
        astar = AStarGrid(grid)
        path = astar.find_path((0, 0), (0, 2))

        assert path is not None
        assert _is_valid_path(grid, path, (0, 0), (0, 2))
        # Direct route cost: 99 + 1 = 100; detour cost: 1+1+1+1+1+1 = 6
        assert _path_cost(grid, path) == 6
        # The path must NOT go through (0,1)
        assert (0, 1) not in path

    def test_no_path_exists(self) -> None:
        """Fully blocked target — no path should be returned."""
        grid = [
            [1, 0, 1],
            [0, 0, 0],
            [1, 0, 1],
        ]
        astar = AStarGrid(grid)
        path = astar.find_path((0, 0), (0, 2))

        assert path is None

    def test_start_equals_end(self) -> None:
        """When start == end, return a single-element list."""
        grid = [
            [1, 1],
            [1, 1],
        ]
        astar = AStarGrid(grid)
        path = astar.find_path((1, 1), (1, 1))

        assert path == [(1, 1)]

    def test_invalid_coordinates(self) -> None:
        """Out-of-bounds start or end must raise ValueError."""
        grid = [
            [1, 1],
            [1, 1],
        ]
        astar = AStarGrid(grid)

        with pytest.raises(ValueError):
            astar.find_path((-1, 0), (0, 0))

        with pytest.raises(ValueError):
            astar.find_path((0, 0), (5, 5))

        with pytest.raises(ValueError):
            astar.find_path((0, 0), (0, 10))
```

## How it works

**Core algorithm** — standard A* with a min-heap open set:

1. **`g_score`** tracks the cheapest known cost to reach each cell from the start.
2. **`f_score = g_score + heuristic`** (Manhattan distance) drives the priority queue ordering.
3. When a neighbor's tentative `g` is lower than its recorded `g`, we update `came_from`, `g_score`, and push the improved entry onto the heap. Stale entries are skipped via the `closed_set` check.
4. **Path reconstruction** walks `came_from` backwards from end to start, then reverses.

**Edge cases handled:**
- `start == end` → returns `[start]` immediately
- Wall at start or end → returns `None`
- Out-of-bounds coordinates → raises `ValueError`

**Test coverage:**

| Test | What it verifies |
|---|---|
| `test_simple_path_uniform_grid` | Straight-line path exists, cost = 4 |
| `test_path_around_obstacles` | Navigates around a wall column, cost = 4 |
| `test_weighted_grid_prefers_lower_cost` | Chooses cheap detour (cost 6) over expensive direct route (cost 100) |
| `test_no_path_exists` | Fully enclosed target → `None` |
| `test_start_equals_end` | Returns `[(1,1)]` |
| `test_invalid_coordinates` | Three `ValueError` raises for out-of-bounds inputs |

Each path-validity test asserts both **structural correctness** (contiguous, in-bounds, no walls) via `_is_valid_path` and **optimality** (exact minimum cost) via `_path_cost`.