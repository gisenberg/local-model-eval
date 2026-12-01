Below is a complete implementation plus 6 pytest tests.

Cost convention: the cost of a path is the sum of the grid values of the cells entered after the start cell. The start cell itself is not charged.

```python
# astar_grid.py
from heapq import heappop, heappush
from itertools import count
from typing import Dict, Iterator, List, Optional, Tuple

Coordinate = Tuple[int, int]


class AStarGrid:
    """A* pathfinder for a weighted 4-connected grid."""

    _directions: Tuple[Coordinate, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def __init__(self, grid: List[List[int]]) -> None:
        """Validate and store a rectangular grid where 0 means impassable."""
        self.rows: int = len(grid)
        self.cols: int = len(grid[0]) if self.rows > 0 else 0

        for row in grid:
            if len(row) != self.cols:
                raise ValueError("grid must be rectangular")
            for cost in row:
                if not isinstance(cost, int) or cost < 0:
                    raise ValueError("grid costs must be non-negative integers")

        self.grid: List[List[int]] = grid

    def find_path(self, start: Coordinate, end: Coordinate) -> Optional[List[Coordinate]]:
        """Return an optimal 4-directional path from start to end, or None if unreachable."""
        if not self._in_bounds(start) or not self._in_bounds(end):
            raise ValueError("start or end is out of bounds")

        if self._is_wall(start) or self._is_wall(end):
            return None

        if start == end:
            return [start]

        open_set: List[Tuple[int, int, int, Coordinate]] = []
        tie_breaker: Iterator[int] = count()

        heappush(open_set, (self._manhattan(start, end), 0, next(tie_breaker), start))

        came_from: Dict[Coordinate, Coordinate] = {}
        g_score: Dict[Coordinate, int] = {start: 0}

        while open_set:
            _current_f: int
            stored_g: int
            current: Coordinate
            _current_f, stored_g, _, current = heappop(open_set)

            if stored_g != g_score.get(current):
                continue

            if current == end:
                return self._reconstruct_path(came_from, end)

            for neighbor in self._neighbors(current):
                tentative_g: int = stored_g + self.grid[neighbor[0]][neighbor[1]]

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    f_score: int = tentative_g + self._manhattan(neighbor, end)
                    heappush(open_set, (f_score, tentative_g, next(tie_breaker), neighbor))

        return None

    def _in_bounds(self, cell: Coordinate) -> bool:
        """Return True if cell lies inside the grid."""
        row: int
        col: int
        row, col = cell
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _is_wall(self, cell: Coordinate) -> bool:
        """Return True if cell is impassable; cell must be in bounds."""
        row: int
        col: int
        row, col = cell
        return self.grid[row][col] == 0

    def _manhattan(self, a: Coordinate, b: Coordinate) -> int:
        """Return the Manhattan distance between two coordinates."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, cell: Coordinate) -> Iterator[Coordinate]:
        """Yield passable, in-bounds 4-directional neighbors of cell."""
        row: int
        col: int
        row, col = cell

        for direction in self._directions:
            dr: int
            dc: int
            dr, dc = direction

            neighbor: Coordinate = (row + dr, col + dc)
            if self._in_bounds(neighbor) and not self._is_wall(neighbor):
                yield neighbor

    def _reconstruct_path(
        self, came_from: Dict[Coordinate, Coordinate], end: Coordinate
    ) -> List[Coordinate]:
        """Build the path from start to end using predecessor links."""
        path: List[Coordinate] = [end]

        while path[-1] in came_from:
            path.append(came_from[path[-1]])

        path.reverse()
        return path
```

```python
# test_astar_grid.py
import pytest

from heapq import heappop, heappush
from typing import Dict, List, Optional, Tuple

from astar_grid import AStarGrid

Coordinate = Tuple[int, int]


def is_valid_path(
    grid: List[List[int]],
    path: Optional[List[Coordinate]],
    start: Coordinate,
    end: Coordinate,
) -> bool:
    """Return True if path is a valid 4-connected path from start to end."""
    if path is None or not path:
        return False

    if path[0] != start or path[-1] != end:
        return False

    rows: int = len(grid)
    cols: int = len(grid[0]) if rows else 0

    for cell in path:
        row: int
        col: int
        row, col = cell

        if not (0 <= row < rows and 0 <= col < cols):
            return False
        if grid[row][col] == 0:
            return False

    for pair in zip(path, path[1:]):
        a: Coordinate
        b: Coordinate
        a, b = pair

        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            return False

    return True


def path_cost(grid: List[List[int]], path: List[Coordinate]) -> int:
    """Return total cost of entering cells after the start cell."""
    total: int = 0

    for cell in path[1:]:
        row: int
        col: int
        row, col = cell
        total += grid[row][col]

    return total


def dijkstra_min_cost(
    grid: List[List[int]], start: Coordinate, end: Coordinate
) -> Optional[int]:
    """Independent reference solver used to verify optimality in tests."""
    rows: int = len(grid)
    cols: int = len(grid[0]) if rows else 0

    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        return None
    if not (0 <= end[0] < rows and 0 <= end[1] < cols):
        return None
    if grid[start[0]][start[1]] == 0 or grid[end[0]][end[1]] == 0:
        return None
    if start == end:
        return 0

    heap: List[Tuple[int, Coordinate]] = [(0, start)]
    best: Dict[Coordinate, int] = {start: 0}

    while heap:
        cost: int
        cell: Coordinate
        cost, cell = heappop(heap)

        if cost != best.get(cell):
            continue

        if cell == end:
            return cost

        row: int
        col: int
        row, col = cell

        for dr: int, dc: int in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr: int = row + dr
            nc: int = col + dc
            neighbor: Coordinate = (nr, nc)

            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] == 0:
                continue

            new_cost: int = cost + grid[nr][nc]

            if neighbor not in best or new_cost < best[neighbor]:
                best[neighbor] = new_cost
                heappush(heap, (new_cost, neighbor))

    return None


def assert_valid_and_optimal(
    grid: List[List[int]],
    path: Optional[List[Coordinate]],
    start: Coordinate,
    end: Coordinate,
    expected_cost: int,
) -> None:
    """Assert that path is valid and has the known optimal cost."""
    assert path is not None
    assert is_valid_path(grid, path, start, end)

    actual_cost: int = path_cost(grid, path)
    assert actual_cost == expected_cost
    assert actual_cost == dijkstra_min_cost(grid, start, end)


def test_simple_path_on_uniform_grid() -> None:
    grid: List[List[int]] = [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    start: Coordinate = (0, 0)
    end: Coordinate = (2, 2)

    path: Optional[List[Coordinate]] = AStarGrid(grid).find_path(start, end)

    assert_valid_and_optimal(grid, path, start, end, expected_cost=4)


def test_path_around_obstacles() -> None:
    grid: List[List[int]] = [
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    start: Coordinate = (0, 0)
    end: Coordinate = (0, 4)

    path: Optional[List[Coordinate]] = AStarGrid(grid).find_path(start, end)

    assert_valid_and_optimal(grid, path, start, end, expected_cost=12)


def test_weighted_grid_prefers_lower_cost_cells() -> None:
    grid: List[List[int]] = [
        [1, 9, 1],
        [1, 9, 1],
        [1, 1, 1],
    ]
    start: Coordinate = (0, 0)
    end: Coordinate = (0, 2)

    path: Optional[List[Coordinate]] = AStarGrid(grid).find_path(start, end)

    assert_valid_and_optimal(grid, path, start, end, expected_cost=6)
    assert path is not None
    assert (0, 1) not in path


def test_no_path_exists_when_fully_blocked() -> None:
    grid: List[List[int]] = [
        [1, 0, 1],
        [1, 0, 1],
        [1, 0, 1],
    ]
    start: Coordinate = (0, 0)
    end: Coordinate = (2, 2)

    path: Optional[List[Coordinate]] = AStarGrid(grid).find_path(start, end)

    assert path is None
    assert dijkstra_min_cost(grid, start, end) is None

    wall_grid: List[List[int]] = [
        [0, 1],
        [1, 1],
    ]
    wall_solver: AStarGrid = AStarGrid(wall_grid)

    assert wall_solver.find_path((0, 0), (1, 1)) is None
    assert wall_solver.find_path((1, 1), (0, 0)) is None
    assert AStarGrid([[0]]).find_path((0, 0), (0, 0)) is None


def test_start_equals_end() -> None:
    grid: List[List[int]] = [
        [1, 2],
        [3, 4],
    ]
    start: Coordinate = (1, 1)

    path: Optional[List[Coordinate]] = AStarGrid(grid).find_path(start, start)

    assert path == [start]
    assert_valid_and_optimal(grid, path, start, start, expected_cost=0)


def test_invalid_coordinates_raise_value_error() -> None:
    grid: List[List[int]] = [
        [1, 1],
        [1, 1],
    ]
    solver: AStarGrid = AStarGrid(grid)

    with pytest.raises(ValueError):
        solver.find_path((-1, 0), (1, 1))

    with pytest.raises(ValueError):
        solver.find_path((0, 0), (2, 0))

    with pytest.raises(ValueError):
        solver.find_path((0, 2), (0, 0))
```

Run with:

```bash
pytest -q
```