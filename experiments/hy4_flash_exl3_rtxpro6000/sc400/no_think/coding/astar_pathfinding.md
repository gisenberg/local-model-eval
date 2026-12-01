Below is a complete implementation of `AStarGrid` plus 6 pytest tests.

```python
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

Coord = Tuple[int, int]


class AStarGrid:
    """
    A* pathfinding on a weighted 2D grid.

    Grid values represent movement cost to enter a cell:
    - 0 means impassable wall
    - positive integers are valid movement costs

    Movement is 4-directional only: up, down, left, right.
    """

    def __init__(self, grid: List[List[int]]) -> None:
        """
        Initialize the grid.

        Args:
            grid: 2D list of integers where 0 is impassable and positive
                  integers represent movement cost to enter that cell.

        Raises:
            ValueError: If the grid is empty or rows have inconsistent lengths.
        """
        if not grid or not grid[0]:
            raise ValueError("grid must be non-empty")

        row_len = len(grid[0])
        if any(len(row) != row_len for row in grid):
            raise ValueError("grid rows must all have the same length")

        self.grid = grid
        self.rows = len(grid)
        self.cols = row_len

    def _in_bounds(self, coord: Coord) -> bool:
        """
        Return True if a coordinate is within grid bounds.
        """
        row, col = coord
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _is_walkable(self, coord: Coord) -> bool:
        """
        Return True if a coordinate is in bounds and not a wall.
        """
        row, col = coord
        return self._in_bounds(coord) and self.grid[row][col] > 0

    def _manhattan(self, a: Coord, b: Coord) -> int:
        """
        Return Manhattan distance between two coordinates.
        """
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, coord: Coord) -> List[Coord]:
        """
        Return valid 4-directional neighboring coordinates.
        """
        row, col = coord
        candidates: List[Coord] = [
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ]
        return [c for c in candidates if self._is_walkable(c)]

    def _path_cost(self, path: List[Coord]) -> int:
        """
        Return total movement cost of a path.

        The starting cell's cost is not counted because cost is defined as
        the cost to enter a cell.
        """
        if not path:
            return 0
        return sum(self.grid[row][col] for row, col in path[1:])

    def find_path(self, start: Coord, end: Coord) -> Optional[List[Coord]]:
        """
        Find the minimum-cost path from start to end using A*.

        Args:
            start: Starting coordinate as (row, col).
            end: Target coordinate as (row, col).

        Returns:
            List of coordinates from start to end inclusive, or None if no
            path exists.

        Raises:
            ValueError: If start or end is out of bounds.
        """
        if not self._in_bounds(start):
            raise ValueError(f"start coordinate {start} is out of bounds")
        if not self._in_bounds(end):
            raise ValueError(f"end coordinate {end} is out of bounds")

        if not self._is_walkable(start) or not self._is_walkable(end):
            return None

        if start == end:
            return [start]

        # g_score[coord] = best known cost from start to coord
        g_score: Dict[Coord, int] = {start: 0}

        # came_from[coord] = predecessor on best known path to coord
        came_from: Dict[Coord, Coord] = {}

        # Heap entries: (f_score, tie_breaker, coord)
        # tie_breaker avoids comparing Coord objects when f_scores tie.
        open_heap: List[Tuple[int, int, Coord]] = []
        counter = 0

        h_start = self._manhattan(start, end)
        heapq.heappush(open_heap, (h_start, counter, start))
        counter += 1

        closed: set[Coord] = set()

        while open_heap:
            _, _, current = heapq.heappop(open_heap)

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

                row, col = neighbor
                move_cost = self.grid[row][col]
                tentative_g = g_score[current] + move_cost

                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    f_score = tentative_g + self._manhattan(neighbor, end)
                    heapq.heappush(open_heap, (f_score, counter, neighbor))
                    counter += 1

        return None
```

### pytest tests

```python
import pytest

from astar_grid import AStarGrid


def path_cost(grid, path):
    """Helper: compute total cost of a path, excluding start cell cost."""
    return sum(grid[r][c] for r, c in path[1:])


def is_valid_path(grid, path, start, end):
    """Helper: verify path starts/ends correctly and uses adjacent walkable cells."""
    if path is None:
        return False
    if path[0] != start or path[-1] != end:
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


def test_simple_path_uniform_grid():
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
        [1, 1, 1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (2, 3))

    assert is_valid_path(grid, path, (0, 0), (2, 3))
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


def test_no_path_exists_fully_blocked():
    grid = [
        [1, 0, 1],
        [1, 0, 1],
        [1, 0, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((0, 0), (2, 2))

    assert path is None


def test_start_equals_end():
    grid = [
        [1, 1],
        [1, 1],
    ]
    astar = AStarGrid(grid)

    path = astar.find_path((1, 1), (1, 1))

    assert path == [(1, 1)]
    assert path_cost(grid, path) == 0


def test_invalid_coordinates():
    grid = [
        [1, 1],
        [1, 1],
    ]
    astar = AStarGrid(grid)

    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (1, 1))

    with pytest.raises(ValueError):
        astar.find_path((0, 0), (2, 2))


def test_start_or_end_is_wall():
    grid = [
        [0, 1],
        [1, 1],
    ]
    astar = AStarGrid(grid)

    assert astar.find_path((0, 0), (1, 1)) is None
    assert astar.find_path((1, 1), (0, 0)) is None
```

If you save the implementation as `astar_grid.py`, these tests can be run with:

```bash
pytest
```