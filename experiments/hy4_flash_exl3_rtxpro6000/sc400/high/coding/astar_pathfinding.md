Below is a complete implementation of the `AStarGrid` class followed by the requested pytest tests.

### Implementation

```python
import heapq
from typing import List, Tuple, Optional, Dict


class AStarGrid:
    def __init__(self, grid: List[List[int]]) -> None:
        """
        Initialize the AStarGrid with a 2D grid of movement costs.

        Args:
            grid: A 2D list where 0 represents an impassable wall and positive
                  integers represent the cost to enter that cell.
        """
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if self.rows > 0 else 0

    def find_path(
        self, start: Tuple[int, int], end: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Find the minimum-cost path from start to end using A* search.

        Args:
            start: The (row, col) tuple of the starting cell.
            end: The (row, col) tuple of the destination cell.

        Returns:
            A list of (row, col) tuples from start to end inclusive, or None
            if no valid path exists.

        Raises:
            ValueError: If start or end coordinates are outside the grid.
        """
        # Validate bounds
        for r, c in (start, end):
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"Coordinate ({r}, {c}) is out of grid bounds.")

        # Check for walls
        if self.grid[start[0]][start[1]] == 0 or self.grid[end[0]][end[1]] == 0:
            return None

        # Trivial case
        if start == end:
            return [start]

        def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> int:
            """Return the Manhattan distance between two grid cells."""
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        # Min-heap for the open set: (f_score, tie_breaker, node)
        open_set: List[Tuple[int, int, Tuple[int, int]]] = []
        counter = 0
        heapq.heappush(open_set, (heuristic(start, end), counter, start))

        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {start: 0}
        f_score: Dict[Tuple[int, int], float] = {start: heuristic(start, end)}

        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while open_set:
            _, _, current = heapq.heappop(open_set)

            if current == end:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            for dr, dc in directions:
                nr, nc = current[0] + dr, current[1] + dc
                neighbor = (nr, nc)

                if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                    continue
                if self.grid[nr][nc] == 0:  # wall
                    continue

                tentative_g = g_score[current] + self.grid[nr][nc]

                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + heuristic(neighbor, end)
                    f_score[neighbor] = f
                    counter += 1
                    heapq.heappush(open_set, (f, counter, neighbor))

        return None
```

### Pytest Tests

```python
import pytest


def test_simple_path_uniform_grid():
    grid = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (2, 2))

    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (2, 2)
    # Ensure all steps are adjacent (4-directional)
    for p1, p2 in zip(path, path[1:]):
        assert abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]) == 1
    # Optimality: 4 moves, each costing 1
    cost = sum(grid[r][c] for r, c in path[1:])
    assert cost == 4


def test_path_around_obstacles():
    grid = [[1, 0, 1], [1, 0, 1], [1, 1, 1]]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (0, 2))

    assert path is not None
    assert path == [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)]
    cost = sum(grid[r][c] for r, c in path[1:])
    assert cost == 6


def test_weighted_grid():
    grid = [[1, 10, 1], [1, 10, 1], [1, 1, 1]]
    astar = AStarGrid(grid)
    path = astar.find_path((0, 0), (0, 2))

    assert path is not None
    assert (0, 1) not in path  # avoids the high-cost middle column
    cost = sum(grid[r][c] for r, c in path[1:])
    assert cost == 6  # detour is cheaper than going straight through cost-10 cells


def test_no_path_exists():
    grid = [[1, 0, 1], [0, 0, 0], [1, 0, 1]]
    astar = AStarGrid(grid)
    assert astar.find_path((0, 0), (2, 2)) is None


def test_start_equals_end():
    grid = [[1, 1], [1, 1]]
    astar = AStarGrid(grid)
    assert astar.find_path((1, 1), (1, 1)) == [(1, 1)]

    # If the start/end cell is a wall, return None
    grid[1][1] = 0
    astar2 = AStarGrid(grid)
    assert astar2.find_path((1, 1), (1, 1)) is None


def test_invalid_coordinates():
    grid = [[1, 1], [1, 1]]
    astar = AStarGrid(grid)

    with pytest.raises(ValueError):
        astar.find_path((-1, 0), (1, 1))
    with pytest.raises(ValueError):
        astar.find_path((0, 0), (2, 2))
```

These tests verify that the path is valid (correct start/end, adjacent steps, avoids walls) and that the total cost matches the expected minimum, confirming the optimality of the A* implementation.