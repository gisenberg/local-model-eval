Below is a complete implementation of `AStarGrid` plus 6 pytest tests.

```python
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Set, Tuple

Coord = Tuple[int, int]


class AStarGrid:
    """
    A* pathfinding over a weighted 2D grid.

    Grid values represent movement cost to enter a cell:
    - 0 means impassable wall
    - positive integers are valid movement costs

    Movement is 4-directional only: up, down, left, right.
    """

    def __init__(self, grid: List[List[int]]) -> None:
        """
        Initialize the grid.

        Args:
            grid: 2D list of non-negative integers where 0 means wall and
                  positive integers represent movement cost.

        Raises:
            ValueError: If the grid is empty, ragged, or contains negative costs.
        """
        if not grid or not grid[0]:
            raise ValueError("grid must be non-empty")

        width = len(grid[0])
        if any(len(row) != width for row in grid):
            raise ValueError("grid must be rectangular")

        if any(cost < 0 for row in grid for cost in row):
            raise ValueError("grid costs must be non-negative")

        self.grid = grid
        self.rows = len(grid)
        self.cols = width

    def _in_bounds(self, coord: Coord) -> bool:
        """
        Return True if coord is inside the grid bounds.
        """
        row, col = coord
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _is_wall(self, coord: Coord) -> bool:
        """
        Return True if coord is an impassable wall.
        """
        row, col = coord
        return self.grid[row][col] == 0

    def _manhattan(self, a: Coord, b: Coord) -> int:
        """
        Return Manhattan distance between two coordinates.
        """
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, coord: Coord) -> List[Coord]:
        """
        Return valid 4-directional neighbors of coord that are in bounds and not walls.
        """
        row, col = coord
        candidates: List[Coord] = [
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ]
        return [c for c in candidates if self._in_bounds(c) and not self._is_wall(c)]

    def find_path(self, start: Coord, end: Coord) -> Optional[List[Coord]]:
        """
        Find the minimum-cost path from start to end using A*.

        Args:
            start: Starting coordinate as (row, col).
            end: Target coordinate as (row, col).

        Returns:
            List of coordinates from start to end inclusive, or None if no path exists.

        Raises:
            ValueError: If start or end is out of bounds.
        """
        if not self._in_bounds(start):
            raise ValueError(f"start coordinate out of bounds: {start}")
        if not self._in_bounds(end):
            raise ValueError(f"end coordinate out of bounds: {end}")

        if self._is_wall(start) or self._is_wall(end):
            return None

        if start == end:
            return [start]

        open_heap: List[Tuple[int, int, Coord]] = []
        heapq.heappush(open_heap, (self._manhattan(start, end), 0, start))

        came_from: Dict[Coord, Coord] = {}
        g_score: Dict[Coord, int] = {start: 0}

        closed: Set[Coord] = set()

        while open_heap:
            _, current_g, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            if current == end:
                path: List[Coord] = [current]
                while path[-1] != start:
                    path.append(came_from[path[-1]])
                path.reverse()
                return path

            closed.add(current)

            for neighbor in self._neighbors(current):
                if neighbor in closed:
                    continue

                move_cost = self.grid[neighbor[0]][neighbor[1]]
                tentative_g = current_g + move_cost

                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self._manhattan(neighbor, end)
                    heapq.heappush(open_heap, (f_score, tentative_g, neighbor))

        return None
```

### `test_astar_grid.py`

```python
import pytest

from astar import AStarGrid


def path_cost(grid, path):
    """Return total movement cost of a path, excluding the start cell."""
    return sum(grid[r][c] for r, c in path[1:])


def is_valid_path(grid, path, start, end):
    """Check that a path is contiguous, in bounds, avoids walls, and connects start/end."""
    if path is None:
        return False
    if not path or path[0] != start or path[-1] != end:
        return False

    rows, cols = len(grid), len(grid[0])
    for r, c in path:
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        if grid[r][c] == 0:
            return False

    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        if abs(r1 - r2) + abs(c1 - c2) != 1:
            return False

    return True


def test_simple_path_on_uniform_grid():
    grid = [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (2, 2))

    assert is_valid_path(grid, path, (0, 0), (2, 2))
    assert path_cost(grid, path) == 4


def test_path_around_obstacles():
    grid = [
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        [1, 0, 1, 1],
        [1, 1, 1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (3, 3))

    assert is_valid_path(grid, path, (0, 0), (3, 3))
    assert path_cost(grid, path) == 6


def test_weighted_grid_prefers_lower_cost_cells():
    grid = [
        [1, 9, 1, 1, 1],
        [1, 9, 1, 9, 1],
        [1, 1, 1, 9, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (2, 4))

    assert is_valid_path(grid, path, (0, 0), (2, 4))
    assert path_cost(grid, path) == 6

    # The direct top-row route costs 12: 9 + 1 + 1 + 1
    # The optimal route goes down around the expensive wall-like column.
    assert (1, 9) not in path
    assert (1, 1) not in path


def test_no_path_exists_fully_blocked():
    grid = [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (0, 2))

    # There is still a path around the wall in this grid, so use a fully blocked case:
    assert path is not None

    blocked_grid = [
        [1, 0, 1],
        [1, 0, 1],
        [1, 0, 1],
    ]
    blocked_astar = AStarGrid(blocked_grid)

    blocked_path = blocked_astar.find_path((0, 0), (2, 2))

    assert blocked_path is None


def test_start_equals_end():
    grid = [
        [1, 1],
        [1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((1, 1), (1, 1))

    assert path == [(1, 1)]
    assert path_cost(grid, path) == 0


def test_invalid_coordinates_and_walls():
    grid = [
        [1, 0],
        [1, 1],
    ]
    astar = AStarGrid(grid)

    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (1, 1))

    with pytest.raises(ValueError):
        astar.find_path((0, 0), (2, 2))

    assert astar.find_path((0, 0), (0, 1)) is None
    assert astar.find_path((0, 1), (1, 1)) is None
```

Run with:

```bash
pytest -q
```