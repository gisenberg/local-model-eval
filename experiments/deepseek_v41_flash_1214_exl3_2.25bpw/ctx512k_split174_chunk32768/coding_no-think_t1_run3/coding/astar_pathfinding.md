```python
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

Coord = Tuple[int, int]


class AStarGrid:
    """A* pathfinding on a weighted 2D grid with 4-directional movement."""

    def __init__(self, grid: List[List[int]]) -> None:
        """
        Initialize the grid.

        Args:
            grid: 2D list of ints. 0 means impassable wall; positive values
                  represent the cost of entering that cell.

        Raises:
            ValueError: If the grid is empty or rows have inconsistent lengths.
        """
        if not grid or not grid[0]:
            raise ValueError("Grid must be non-empty.")
        row_len = len(grid[0])
        if any(len(row) != row_len for row in grid):
            raise ValueError("All rows must have the same length.")
        self.grid: List[List[int]] = grid
        self.rows: int = len(grid)
        self.cols: int = row_len

    def _in_bounds(self, pos: Coord) -> bool:
        """Return True if (row, col) is within the grid bounds."""
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _is_wall(self, pos: Coord) -> bool:
        """Return True if the cell at pos is a wall (cost 0)."""
        r, c = pos
        return self.grid[r][c] == 0

    def _heuristic(self, a: Coord, b: Coord) -> int:
        """Manhattan distance heuristic between two coordinates."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, pos: Coord) -> List[Coord]:
        """Return valid 4-directional neighbor coordinates."""
        r, c = pos
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [n for n in candidates if self._in_bounds(n)]

    def path_cost(self, path: List[Coord]) -> int:
        """
        Compute total movement cost of a path.

        The starting cell is not charged; every subsequent cell is charged
        its entry cost (per the grid definition).
        """
        return sum(self.grid[r][c] for r, c in path[1:])

    def find_path(self, start: Coord, end: Coord) -> Optional[List[Coord]]:
        """
        Find the minimum-cost path from start to end using A*.

        Args:
            start: (row, col) coordinate of the starting cell.
            end:   (row, col) coordinate of the goal cell.

        Returns:
            List of (row, col) coordinates from start to end inclusive, or
            None if no path exists.

        Raises:
            ValueError: If start or end is out of bounds.
        """
        if not self._in_bounds(start):
            raise ValueError(f"Start coordinate {start} is out of bounds.")
        if not self._in_bounds(end):
            raise ValueError(f"End coordinate {end} is out of bounds.")

        if self._is_wall(start) or self._is_wall(end):
            return None

        if start == end:
            return [start]

        # Open set as a min-heap of (f_score, g_score, coord)
        open_heap: List[Tuple[int, int, Coord]] = []
        # Best known g-score per coordinate
        g_score: Dict[Coord, int] = {start: 0}
        came_from: Dict[Coord, Coord] = {}
        closed: set[Coord] = set()

        h0 = self._heuristic(start, end)
        heapq.heappush(open_heap, (h0, 0, start))

        while open_heap:
            f, g, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            if current == end:
                # Reconstruct path
                path: List[Coord] = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            closed.add(current)

            for neighbor in self._neighbors(current):
                if neighbor in closed:
                    continue
                if self._is_wall(neighbor):
                    continue

                tentative_g = g + self.grid[neighbor[0]][neighbor[1]]
                if neighbor in g_score and tentative_g >= g_score[neighbor]:
                    continue

                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                f_neighbor = tentative_g + self._heuristic(neighbor, end)
                heapq.heappush(open_heap, (f_neighbor, tentative_g, neighbor))

        return None
```

Now the tests:

```python
import pytest
from astar_grid import AStarGrid


def _is_valid_path(grid, path, start, end):
    """Assert path continuity, endpoints, and no walls."""
    assert path is not None
    assert path[0] == start
    assert path[-1] == end
    for i in range(len(path) - 1):
        (r1, c1), (r2, c2) = path[i], path[i + 1]
        assert abs(r1 - r2) + abs(c1 - c2) == 1, "Non-adjacent step"
    for r, c in path:
        assert grid[r][c] > 0, f"Path passes through wall at {(r, c)}"


def test_simple_uniform_grid():
    """Path on a uniform-cost grid goes start->end with minimal Manhattan steps."""
    grid = [[1] * 5 for _ in range(5)]
    a = AStarGrid(grid)
    path = a.find_path((0, 0), (4, 4))
    _is_valid_path(grid, path, (0, 0), (4, 4))
    # Minimum cost = 8 steps * cost 1 = 8
    assert a.path_cost(path) == 8
    assert len(path) == 9


def test_path_around_obstacles():
    """Path detours around a wall block; length reflects detour."""
    grid = [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 1, 1],
        [1, 0, 0, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    a = AStarGrid(grid)
    path = a.find_path((1, 0), (2, 3))
    _is_valid_path(grid, path, (1, 0), (2, 3))
    # Straight-line impossible; must route around the wall block.
    # Shortest route: (1,0)->(0,0)->(0,1)->(0,2)->(0,3)->(1,3)->(2,3) = 6 steps
    assert a.path_cost(path) == 6


def test_weighted_grid_prefers_low_cost():
    """Optimal path takes longer but lower-cost route over short expensive one."""
    grid = [
        [1, 1, 1, 1, 1],
        [1, 9, 9, 9, 1],
        [1, 9, 9, 9, 1],
        [1, 1, 1, 1, 1],
    ]
    a = AStarGrid(grid)
    path = a.find_path((1, 0), (1, 4))
    _is_valid_path(grid, path, (1, 0), (1, 4))
    # Cheap route: go up, across row 0, back down = costs 1+1*4+1 = 6
    # Direct route across row 1 costs 9+9+9+9 = 36
    assert a.path_cost(path) == 6


def test_no_path_exists():
    """When the goal is fully blocked, find_path returns None."""
    grid = [
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
    ]
    a = AStarGrid(grid)
    assert a.find_path((0, 0), (0, 4)) is None


def test_start_equals_end():
    """When start equals end, return [start]."""
    grid = [[1, 1], [1, 1]]
    a = AStarGrid(grid)
    assert a.find_path((0, 0), (0, 0)) == [(0, 0)]


def test_invalid_and_wall_coordinates():
    """Out-of-bounds raises ValueError; wall endpoints return None."""
    grid = [
        [1, 0, 1],
        [1, 1, 1],
    ]
    a = AStarGrid(grid)

    with pytest.raises(ValueError):
        a.find_path((-1, 0), (1, 0))
    with pytest.raises(ValueError):
        a.find_path((0, 0), (10, 10))

    # Start is a wall
    assert a.find_path((0, 1), (1, 0)) is None
    # End is a wall
    assert a.find_path((0, 0), (0, 1)) is None
```