## `a_star.py`

```python
"""A* pathfinding on a weighted 2D grid.

Grid convention
---------------
* ``grid[r][c] == 0``  -> impassable wall
* ``grid[r][c] > 0``   -> cost to *enter* that cell

The cost of a path is therefore the sum of the costs of every cell the path
*enters*, i.e. the start cell is free and the goal cell is paid for.
"""

from __future__ import annotations

import heapq
from itertools import count
from typing import Dict, Iterator, List, Optional, Set, Tuple

Coord = Tuple[int, int]

# 4-directional movement: up, down, left, right (no diagonals).
_MOVES: Tuple[Coord, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def path_cost(grid: List[List[int]], path: List[Coord]) -> int:
    """Return the total movement cost of ``path`` (cost of every entered cell)."""
    return sum(grid[r][c] for r, c in path[1:])


class AStarGrid:
    """A* search over a 2D grid of integer movement costs."""

    __slots__ = ("_grid", "_rows", "_cols")

    def __init__(self, grid: List[List[int]]) -> None:
        """Validate and store a rectangular grid of non-negative costs.

        Args:
            grid: 2D list where ``0`` marks a wall and any positive int is the
                cost to enter that cell.

        Raises:
            ValueError: if the grid is empty, ragged, or contains a negative
                or non-integer cost.
        """
        if not grid or not grid[0]:
            raise ValueError("grid must be a non-empty 2D list")

        cols = len(grid[0])
        if any(len(row) != cols for row in grid):
            raise ValueError("all grid rows must have the same length")

        for r, row in enumerate(grid):
            for c, cost in enumerate(row):
                if not isinstance(cost, int) or cost < 0:
                    raise ValueError(
                        f"grid[{r}][{c}] must be a non-negative int, got {cost!r}"
                    )

        self._grid: List[List[int]] = [list(row) for row in grid]
        self._rows = len(grid)
        self._cols = cols

    # ------------------------------------------------------------------ API

    def find_path(self, start: Coord, end: Coord) -> Optional[List[Coord]]:
        """Return the minimum-cost path from ``start`` to ``end``, or ``None``.

        The path is a list of ``(row, col)`` coordinates beginning at ``start``
        and ending at ``end`` inclusive. Movement is 4-directional.

        Args:
            start: ``(row, col)`` of the origin cell.
            end: ``(row, col)`` of the goal cell.

        Returns:
            The optimal path, ``[start]`` when ``start == end``, or ``None`` if
            the goal is unreachable (including when either endpoint is a wall).

        Raises:
            ValueError: if either coordinate is out of bounds or not an int.
        """
        self._check_coord(start, "start")
        self._check_coord(end, "end")

        # Walls are checked before the trivial case: a path may not sit on a wall.
        if self._is_wall(start) or self._is_wall(end):
            return None
        if start == end:
            return [start]

        tie = count()  # deterministic tie-breaking, keeps heap comparisons cheap
        open_heap: List[Tuple[int, int, int, Coord]] = [
            (self._heuristic(start, end), next(tie), 0, start)
        ]
        g_score: Dict[Coord, int] = {start: 0}
        came_from: Dict[Coord, Coord] = {}
        closed: Set[Coord] = set()

        while open_heap:
            _f, _tie, g, current = heapq.heappop(open_heap)

            if current in closed:          # stale heap entry -> skip
                continue
            if current == end:
                return self._reconstruct(came_from, current)
            closed.add(current)

            for neighbour in self._neighbours(current):
                if neighbour in closed:
                    continue
                tentative_g = g + self._grid[neighbour[0]][neighbour[1]]
                known_g = g_score.get(neighbour)
                if known_g is None or tentative_g < known_g:
                    g_score[neighbour] = tentative_g
                    came_from[neighbour] = current
                    f = tentative_g + self._heuristic(neighbour, end)
                    heapq.heappush(open_heap, (f, next(tie), tentative_g, neighbour))

        return None

    # ------------------------------------------------------------- internals

    def _check_coord(self, coord: Coord, name: str) -> None:
        """Raise ``ValueError`` unless ``coord`` is an in-bounds int pair."""
        if (
            not isinstance(coord, tuple)
            or len(coord) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in coord)
        ):
            raise ValueError(f"{name} must be a tuple of two ints, got {coord!r}")
        r, c = coord
        if not (0 <= r < self._rows and 0 <= c < self._cols):
            raise ValueError(
                f"{name} {coord} is out of bounds for grid {self._rows}x{self._cols}"
            )

    def _is_wall(self, coord: Coord) -> bool:
        """Return ``True`` if ``coord`` is an impassable cell."""
        return self._grid[coord[0]][coord[1]] == 0

    def _neighbours(self, coord: Coord) -> Iterator[Coord]:
        """Yield the in-bounds, passable 4-directional neighbours of ``coord``."""
        r, c = coord
        for dr, dc in _MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self._rows and 0 <= nc < self._cols:
                if self._grid[nr][nc] != 0:
                    yield (nr, nc)

    @staticmethod
    def _heuristic(a: Coord, b: Coord) -> int:
        """Manhattan distance.

        Admissible and consistent because every passable cell costs at least 1,
        so the true remaining cost is never less than the number of steps left.
        """
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    @staticmethod
    def _reconstruct(came_from: Dict[Coord, Coord], current: Coord) -> List[Coord]:
        """Walk parent pointers back to the start and return the path forwards."""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path
```

**Why the result is optimal:** every passable cell has cost ≥ 1, so the Manhattan heuristic never overestimates the remaining cost (admissible) and satisfies `h(n) ≤ cost(n, n') + h(n')` (consistent). With a consistent heuristic, the first time A\* pops a node it has the optimal `g`, so closing nodes is safe and the goal is reached with minimum total cost.

---

## `test_a_star.py`

```python
import pytest

from a_star import AStarGrid, path_cost


def assert_valid_path(grid, path, start, end):
    """Assert `path` is a real, contiguous, wall-free route from start to end."""
    assert path is not None, "expected a path"
    assert path[0] == start
    assert path[-1] == end

    rows, cols = len(grid), len(grid[0])
    for r, c in path:
        assert 0 <= r < rows and 0 <= c < cols, "path leaves the grid"
        assert grid[r][c] != 0, "path crosses a wall"

    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1, "step is diagonal or non-adjacent"


def test_simple_path_on_uniform_grid():
    """On a grid of all 1s the optimal path is a shortest Manhattan route."""
    grid = [[1] * 4 for _ in range(3)]
    start, end = (0, 0), (2, 3)

    path = AStarGrid(grid).find_path(start, end)

    assert_valid_path(grid, path, start, end)
    assert len(path) == 6                       # 5 steps
    assert path_cost(grid, path) == 5           # 5 steps * cost 1 == Manhattan distance


def test_path_around_obstacles():
    """A solid wall block forces a detour; the detour cost is 8, not 5."""
    grid = [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ]
    start, end = (0, 0), (4, 4)

    path = AStarGrid(grid).find_path(start, end)

    assert_valid_path(grid, path, start, end)
    assert path_cost(grid, path) == 8           # 8 steps around the block
    assert all(grid[r][c] != 0 for r, c in path)


def test_weighted_grid_prefers_lower_cost_cells():
    """The straight row costs 19; the cheap detour costs 7 and must be chosen."""
    grid = [
        [1, 9, 9, 1],
        [1, 9, 9, 1],
        [1, 1, 1, 1],
    ]
    start, end = (0, 0), (0, 3)

    path = AStarGrid(grid).find_path(start, end)

    assert_valid_path(grid, path, start, end)
    assert path_cost(grid, path) == 7           # 7 cheap steps
    assert all(grid[r][c] != 9 for r, c in path)  # expensive cells avoided
    assert len(path) == 8


def test_no_path_exists_when_fully_blocked():
    """Unreachable goal -> None; wall endpoints -> None."""
    grid = [
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [0, 0, 0, 1],
    ]
    astar = AStarGrid(grid)

    assert astar.find_path((0, 0), (0, 3)) is None   # wall column splits the grid
    assert astar.find_path((0, 0), (0, 0)) == [(0, 0)]
    assert astar.find_path((2, 0), (0, 3)) is None   # start is a wall
    assert astar.find_path((0, 0), (2, 2)) is None   # end is a wall


def test_start_equals_end():
    """A degenerate query returns the single-cell path."""
    grid = [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)

    assert astar.find_path((1, 0), (1, 0)) == [(1, 0)]
    assert astar.find_path((2, 2), (2, 2)) == [(2, 2)]
    assert path_cost(grid, astar.find_path((1, 0), (1, 0))) == 0

    # A start/end that is itself a wall is not a valid path.
    assert astar.find_path((1, 1), (1, 1)) is None


def test_invalid_coordinates_raise_value_error():
    """Out-of-bounds and malformed coordinates raise ValueError."""
    grid = [[1, 1], [1, 1]]
    astar = AStarGrid(grid)

    for bad in [(-1, 0), (0, -1), (2, 0), (0, 2), (5, 5)]:
        with pytest.raises(ValueError):
            astar.find_path(bad, (0, 0))
        with pytest.raises(ValueError):
            astar.find_path((0, 0), bad)

    with pytest.raises(ValueError):
        AStarGrid([[1, 0], [1]]).find_path((0, 0), (1, 0))   # ragged grid
    with pytest.raises(ValueError):
        AStarGrid([[1, -1], [1, 1]]).find_path((0, 0), (1, 1))  # negative cost
```

Run with:

```bash
pytest -v test_a_star.py
```

**Complexity:** `O(V log V)` time and `O(V)` memory for `V = rows × cols`, since each cell is pushed/popped a bounded number of times from the heap.