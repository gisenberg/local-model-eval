```python
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

Coordinate = Tuple[int, int]


class AStarGrid:
    """A* pathfinder over a weighted 2D grid with 4-directional movement."""

    def __init__(self, grid: List[List[int]]) -> None:
        """Store the grid; 0 means wall, positive values are movement costs."""
        if not grid or not grid[0]:
            raise ValueError("Grid must be non-empty")
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        for row in grid:
            if len(row) != self.cols:
                raise ValueError("Grid must be rectangular")

    def _in_bounds(self, r: int, c: int) -> bool:
        """Return True if (r, c) lies inside the grid."""
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _is_wall(self, r: int, c: int) -> bool:
        """Return True if the cell at (r, c) is impassable."""
        return self.grid[r][c] == 0

    def _heuristic(self, a: Coordinate, b: Coordinate) -> int:
        """Manhattan distance between two coordinates."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, pos: Coordinate) -> List[Coordinate]:
        """Return in-bounds, non-wall 4-directional neighbors of pos."""
        r, c = pos
        result: List[Coordinate] = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if self._in_bounds(nr, nc) and not self._is_wall(nr, nc):
                result.append((nr, nc))
        return result

    def find_path(
        self, start: Coordinate, end: Coordinate
    ) -> Optional[List[Coordinate]]:
        """Find the minimum-cost path from start to end (inclusive).

        Returns None if no path exists, [start] if start == end, or None if
        either endpoint is a wall. Raises ValueError if endpoints are out of
        bounds.
        """
        if not self._in_bounds(*start) or not self._in_bounds(*end):
            raise ValueError("Start or end coordinate is out of bounds")
        if self._is_wall(*start) or self._is_wall(*end):
            return None
        if start == end:
            return [start]

        # Open set as a heap of (f, g, counter, position) to break ties.
        open_heap: List[Tuple[int, int, int, Coordinate]] = []
        counter = 0
        heapq.heappush(
            open_heap,
            (self._heuristic(start, end), 0, counter, start),
        )
        counter += 1

        g_score: Dict[Coordinate, int] = {start: 0}
        came_from: Dict[Coordinate, Coordinate] = {}
        closed: set[Coordinate] = set()

        while open_heap:
            f, g, _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == end:
                return self._reconstruct(came_from, current)
            closed.add(current)

            for neighbor in self._neighbors(current):
                if neighbor in closed:
                    continue
                step_cost = self.grid[neighbor[0]][neighbor[1]]
                tentative_g = g + step_cost
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current
                    f_new = tentative_g + self._heuristic(neighbor, end)
                    heapq.heappush(open_heap, (f_new, tentative_g, counter, neighbor))
                    counter += 1

        return None

    @staticmethod
    def _reconstruct(
        came_from: Dict[Coordinate, Coordinate], end: Coordinate
    ) -> List[Coordinate]:
        """Rebuild the path from came_from pointers, start to end."""
        path: List[Coordinate] = [end]
        node = end
        while node in came_from:
            node = came_from[node]
            path.append(node)
        path.reverse()
        return path

    def path_cost(self, path: List[Coordinate]) -> int:
        """Sum of movement costs for the cells entered along the path."""
        if not path:
            return 0
        return sum(self.grid[r][c] for r, c in path[1:])
```

```python
import pytest

from astar import AStarGrid


def test_simple_path_uniform_grid():
    grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (2, 2))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (2, 2)
    assert len(path) == 5  # Manhattan distance + 1
    # step adjacency check
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        assert abs(r0 - r1) + abs(c0 - c1) == 1
    assert astar.path_cost(path) == 4


def test_path_around_obstacles():
    grid = [
        [1, 1, 0, 1],
        [1, 0, 0, 1],
        [1, 1, 0, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (0, 3))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (0, 3)
    # must not cross walls
    assert all(grid[r][c] != 0 for r, c in path)
    # adjacency
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        assert abs(r0 - r1) + abs(c0 - c1) == 1
    # Optimal cost: length 6 path with all 1s
    assert astar.path_cost(path) == len(path) - 1


def test_weighted_grid_prefers_low_cost():
    grid = [
        [1, 9, 9, 9, 1],
        [1, 1, 1, 1, 1],
        [1, 9, 9, 9, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (0, 4))
    assert path is not None
    assert path[0] == (0, 0) and path[-1] == (0, 4)
    # The optimal path goes down, along the cheap middle row, and back up.
    cost = astar.path_cost(path)
    # Cheap path: (0,0)->(1,0)->(1,1)->(1,2)->(1,3)->(1,4)->(0,4) = 1+1+1+1+1+1 = 6
    assert cost == 6
    # Direct top-row path cost would be 1+9+9+9 = 28
    assert cost < 28
    # Ensure path uses middle row
    assert (1, 2) in path


def test_no_path_fully_blocked():
    grid = [
        [1, 0, 1],
        [0, 0, 0],
        [1, 0, 1],
    ]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (2, 2))
    assert path is None


def test_start_equals_end():
    grid = [[0, 0, 1], [0, 1, 1], [1, 1, 1]]
    astar = AStarGrid(grid)
    path = astar.find_path((1, 1), (1, 1))
    assert path == [(1, 1)]


def test_invalid_coordinates():
    grid = [[1, 1], [1, 1]]
    astar = AStarGrid(grid)
    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (0, 0))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (5, 5))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (0, -1))
    # Wall endpoints return None, not exception
    walled = [[0, 1], [1, 1]]
    astar2 = AStarGrid(walled)
    assert astar2.find_path((0, 0), (1, 1)) is None
    assert astar2.find_path((1, 1), (0, 0)) is None
```