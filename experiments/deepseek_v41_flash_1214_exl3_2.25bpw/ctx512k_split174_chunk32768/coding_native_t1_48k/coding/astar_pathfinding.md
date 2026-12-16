```python
import heapq
import pytest
from typing import Dict, List, Optional, Set, Tuple


class AStarGrid:
    """A* pathfinding on a weighted 2D grid using 4-directional movement."""

    def __init__(self, grid: List[List[int]]) -> None:
        """Initialize the grid and validate that it is rectangular and non-empty."""
        if not grid or not grid[0]:
            raise ValueError("Grid must be non-empty")

        self.grid: List[List[int]] = grid
        self.rows: int = len(grid)
        self.cols: int = len(grid[0])

        if any(len(row) != self.cols for row in grid):
            raise ValueError("All grid rows must have the same length")

    def _in_bounds(self, pos: Tuple[int, int]) -> bool:
        """Return True if pos is inside the grid bounds."""
        row, col = pos
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _is_wall(self, pos: Tuple[int, int]) -> bool:
        """Return True if the cell at pos is impassable."""
        row, col = pos
        return self.grid[row][col] == 0

    def _manhattan(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        """Return Manhattan distance between two grid coordinates."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _reconstruct_path(
        self,
        came_from: Dict[Tuple[int, int], Tuple[int, int]],
        current: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Reconstruct the path from start to current using parent links."""
        path: List[Tuple[int, int]] = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def find_path(
        self, start: Tuple[int, int], end: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """Find a minimum-cost 4-directional path from start to end inclusive.

        Movement cost is the cost of entering the destination cell. The start
        cell's cost is not counted. Returns None if no path exists.

        Raises:
            ValueError: If start or end is outside the grid bounds.
        """
        if not self._in_bounds(start) or not self._in_bounds(end):
            raise ValueError("Start or end coordinate is out of bounds")

        if self._is_wall(start) or self._is_wall(end):
            return None

        if start == end:
            return [start]

        open_heap: List[Tuple[int, int, int, Tuple[int, int]]] = []
        counter: int = 0
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed: Set[Tuple[int, int]] = set()

        initial_h = self._manhattan(start, end)
        heapq.heappush(open_heap, (initial_h, counter, 0, start))
        counter += 1

        directions: Tuple[Tuple[int, int], ...] = (
            (-1, 0),  # up
            (1, 0),   # down
            (0, -1),  # left
            (0, 1),   # right
        )

        while open_heap:
            _, _, current_g, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            if g_score.get(current) != current_g:
                continue

            if current == end:
                return self._reconstruct_path(came_from, current)

            closed.add(current)

            row, col = current
            for dr, dc in directions:
                neighbor = (row + dr, col + dc)

                if not self._in_bounds(neighbor):
                    continue
                if self._is_wall(neighbor):
                    continue
                if neighbor in closed:
                    continue

                neighbor_row, neighbor_col = neighbor
                tentative_g = current_g + self.grid[neighbor_row][neighbor_col]

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current

                    h = self._manhattan(neighbor, end)
                    f = tentative_g + h
                    heapq.heappush(
                        open_heap, (f, counter, tentative_g, neighbor)
                    )
                    counter += 1

        return None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def path_cost(path: List[Tuple[int, int]], grid: List[List[int]]) -> int:
    """Return total movement cost of a path, excluding the start cell."""
    return sum(grid[row][col] for row, col in path[1:])


def assert_valid_path(
    path: Optional[List[Tuple[int, int]]],
    grid: List[List[int]],
    start: Tuple[int, int],
    end: Tuple[int, int],
) -> None:
    """Assert that path exists, starts at start, ends at end, and is valid."""
    assert path is not None
    assert path[0] == start
    assert path[-1] == end
    assert len(path) == len(set(path))

    rows = len(grid)
    cols = len(grid[0])

    for row, col in path:
        assert 0 <= row < rows
        assert 0 <= col < cols
        assert grid[row][col] != 0

    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1


def test_simple_path_uniform_grid() -> None:
    """A* finds a shortest path on a uniform-cost grid."""
    grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    astar = AStarGrid(grid)
    start = (0, 0)
    end = (2, 2)

    path = astar.find_path(start, end)

    assert_valid_path(path, grid, start, end)
    assert path_cost(path, grid) == 4


def test_path_around_obstacles() -> None:
    """A* routes around an obstacle barrier with minimum total cost."""
    grid = [
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    astar = AStarGrid(grid)
    start = (0, 0)
    end = (0, 4)

    path = astar.find_path(start, end)

    assert_valid_path(path, grid, start, end)
    assert path_cost(path, grid) == 12


def test_weighted_grid_prefers_lower_cost_cells() -> None:
    """A* chooses a lower-cost detour instead of expensive direct cells."""
    grid = [
        [1, 10, 10, 10, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    astar = AStarGrid(grid)
    start = (0, 0)
    end = (0, 4)

    path = astar.find_path(start, end)

    assert_valid_path(path, grid, start, end)
    assert path_cost(path, grid) == 6
    assert all(grid[row][col] <= 1 for row, col in path)


def test_no_path_exists() -> None:
    """A* returns None when a wall completely blocks the destination."""
    grid = [
        [1, 0, 1],
        [1, 0, 1],
        [1, 0, 1],
    ]
    astar = AStarGrid(grid)

    assert astar.find_path((0, 0), (0, 2)) is None


def test_start_equals_end() -> None:
    """A* returns [start] when start and end are the same valid cell."""
    grid = [[1]]
    astar = AStarGrid(grid)

    assert astar.find_path((0, 0), (0, 0)) == [(0, 0)]


def test_invalid_coordinates_and_walls() -> None:
    """Out-of-bounds coordinates raise ValueError; wall endpoints return None."""
    grid = [[1, 1], [1, 1]]
    astar = AStarGrid(grid)

    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (1, 1))

    with pytest.raises(ValueError):
        astar.find_path((0, 0), (2, 1))

    wall_grid = [[0, 1], [1, 1]]
    wall_astar = AStarGrid(wall_grid)

    assert wall_astar.find_path((0, 0), (1, 1)) is None
    assert wall_astar.find_path((1, 1), (0, 0)) is None
```