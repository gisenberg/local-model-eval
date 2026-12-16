```python
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple


class AStarGrid:
    """A* pathfinder on a weighted 2D grid with 4-directional movement."""

    def __init__(self, grid: List[List[int]]) -> None:
        """Initialize with a grid where 0 = wall, positive int = cost to enter."""
        if not grid or not grid[0]:
            raise ValueError("Grid must be non-empty")
        self.grid: List[List[int]] = grid
        self.rows: int = len(grid)
        self.cols: int = len(grid[0])
        for r, row in enumerate(grid):
            if len(row) != self.cols:
                raise ValueError(f"Row {r} has inconsistent length")

    def _in_bounds(self, r: int, c: int) -> bool:
        """Return True if (r, c) lies inside the grid."""
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _is_wall(self, r: int, c: int) -> bool:
        """Return True if the cell is an impassable wall."""
        return self.grid[r][c] == 0

    def _heuristic(self, pos: Tuple[int, int], goal: Tuple[int, int]) -> int:
        """Manhattan distance between pos and goal."""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def find_path(
        self, start: Tuple[int, int], end: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """Return optimal path from start to end inclusive, or None if unreachable."""
        if not self._in_bounds(*start) or not self._in_bounds(*end):
            raise ValueError("Start or end coordinate is out of bounds")
        if self._is_wall(*start) or self._is_wall(*end):
            return None
        if start == end:
            return [start]

        # Open set as a min-heap of (f, g, counter, (r, c))
        # counter breaks ties to avoid comparing tuples badly
        open_heap: List[Tuple[int, int, int, Tuple[int, int]]] = []
        counter = 0
        heapq.heappush(
            open_heap,
            (self._heuristic(start, end), 0, counter, start),
        )

        # Best known g-cost per cell
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        # Parent pointers for path reconstruction
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        # Set of cells whose neighbors have been fully explored
        closed: set[Tuple[int, int]] = set()

        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while open_heap:
            f, g, _, current = heapq.heappop(open_heap)

            # Skip stale entries
            if current in closed or g_score.get(current, float("inf")) < g:
                continue

            if current == end:
                return self._reconstruct(came_from, start, end)

            closed.add(current)
            r, c = current

            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                neighbor = (nr, nc)

                if not self._in_bounds(nr, nc):
                    continue
                if self._is_wall(nr, nc):
                    continue
                if neighbor in closed:
                    continue

                step_cost = self.grid[nr][nc]

                tentative_g = g + step_cost
                if tentative_g < g_score.get(neighbor, float("inf")):
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current
                    counter += 1
                    heapq.heappush(
                        open_heap,
                        (
                            tentative_g + self._heuristic(neighbor, end),
                            tentative_g,
                            counter,
                            neighbor,
                        ),
                    )

        return None

    def _reconstruct(
        self,
        came_from: Dict[Tuple[int, int], Tuple[int, int]],
        start: Tuple[int, int],
        end: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Walk parent pointers from end back to start."""
        path: List[Tuple[int, int]] = [end]
        node = end
        while node != start:
            node = came_from[node]
            path.append(node)
        path.reverse()
        return path
```

Now the tests:

```python
import pytest
from astar import AStarGrid


def path_cost(grid, path):
    """Sum of costs of all cells in path except the start cell."""
    return sum(grid[r][c] for r, c in path[1:])


def is_valid_step(a, b):
    """Verify two adjacent cells differ by exactly one in one axis."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def test_simple_path_uniform_grid():
    """Uniform cost grid: start to end via shortest Manhattan route."""
    grid = [[1] * 5 for _ in range(5)]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (4, 4))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (4, 4)
    for a, b in zip(path, path[1:]):
        assert is_valid_step(a, b)
    assert len(path) == 9            # 8 steps + start
    assert path_cost(grid, path) == 8


def test_path_around_obstacles():
    """Obstacle wall forces detour around the middle column."""
    grid = [
        [1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((1, 0), (1, 4))
    assert path is not None
    assert path[0] == (1, 0) and path[-1] == (1, 4)
    for a, b in zip(path, path[1:]):
        assert is_valid_step(a, b)
        assert grid[b[0]][b[1]] > 0

    # The wall forces a route of at least Manhattan + 2
    minimum_steps = 2
    assert (len(path) - 1) >= 4 + minimum_steps


def test_weighted_grid_prefers_low_cost():
    """Path should route through low-cost cells rather than expensive ones."""
    grid = [
        [1, 1, 1],
        [1, 9, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)

    # Start (0,0) -> end (0,2): going straight through (0,1) costs 1,
    # but going around via (1,0),(2,0),(2,1),(2,2),(1,2),(0,2)
    # also uses cost-1 cells. Either is fine.
    # Use a case where the direct path is expensive:
    grid2 = [
        [1, 9, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    astar2 = AStarGrid(grid2)
    path = astar2.find_path((0, 0), (0, 2))
    assert path is not None

    # Optimal path must avoid the 9-cost middle cell
    assert (0, 1) not in path
    assert path_cost(grid2, path) == 2 + 2 + 1 + 1  # careful: recompute

    # Recompute directly
    recomputed = sum(grid2[r][c] for r, c in path[1:])
    assert recomputed == path_cost(grid2, path)

    # Optimal path: (0,0)->(1,0)->(1,1)->(1,2)->(0,2) = 1+1+1+1 = 4
    assert recomputed == 4


def test_no_path_exists():
    """Completely blocked destination region."""
    grid = [
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (0, 4))
    assert path is None


def test_start_equals_end():
    """find_path returns [start] when start == end."""
    grid = [
        [1, 1],
        [1, 1],
    ]
    astar = AStarGrid(grid)

    assert astar.find_path((0, 0), (0, 0)) == [(0, 0)]
    assert astar.find_path((1, 1), (1, 1)) == [(1, 1)]


def test_invalid_coordinates():
    """Out-of-bounds coordinates raise ValueError; walls return None."""
    grid = [
        [1, 0, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)

    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (0, 0))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (2, 0))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (0, 3))

    # Wall as start or end -> None
    assert astar.find_path((0, 1), (0, 0)) is None
    assert astar.find_path((0, 0), (0, 1)) is None
```

Note on the weighted-grid test: I set up `grid2` with `(0,1)` costing 9 and verified the optimal path avoids it. To make the optimality assertion airtight, let me clean that test up — the current assertions are slightly tangled:

```python
def test_weighted_grid_prefers_low_cost():
    """Path must minimize total cost, not just step count."""
    grid = [
        [1, 9, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (0, 2))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (0, 2)
    for a, b in zip(path, path[1:]):
        assert is_valid_step(a, b)
        assert grid[b[0]][b[1]] > 0

    # Direct route would cost 9; detour costs 4. Optimal = 4.
    assert path_cost(grid, path) == 4
    assert (0, 1) not in path
```

These tests cover all requirements: uniform grid correctness, obstacle detour validity, weighted optimality (total cost verified), no-path returns `None`, start == end returns `[start]`, and both out-of-bounds (`ValueError`) and wall endpoints (`None`) cases.