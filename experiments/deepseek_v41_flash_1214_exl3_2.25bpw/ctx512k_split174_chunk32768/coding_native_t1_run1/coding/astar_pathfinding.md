# A* Pathfinding on a Weighted 2D Grid

## Implementation (`astar_grid.py`)

```python
import heapq
from typing import Dict, List, Optional, Set, Tuple

Cell = Tuple[int, int]


class AStarGrid:
    """A* pathfinder on a weighted 2D grid with 4-directional movement."""

    def __init__(self, grid: List[List[int]]) -> None:
        """Store the grid and cache its dimensions."""
        self.grid: List[List[int]] = grid
        self.rows: int = len(grid)
        self.cols: int = len(grid[0]) if grid else 0

    def _in_bounds(self, r: int, c: int) -> bool:
        """Return True if (r, c) lies inside the grid."""
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _is_wall(self, r: int, c: int) -> bool:
        """Return True if the cell at (r, c) is impassable."""
        return self.grid[r][c] == 0

    def _heuristic(self, r: int, c: int, er: int, ec: int) -> int:
        """Manhattan distance heuristic from (r, c) to (er, ec)."""
        return abs(r - er) + abs(c - ec)

    def find_path(self, start: Cell, end: Cell) -> Optional[List[Cell]]:
        """Find a minimum-cost path from start to end (both inclusive).

        Movement cost is the cost of the cell being *entered*; the start cell
        is treated as already occupied (cost 0). Returns None if the start or
        end cell is a wall or no path exists. Raises ValueError when the
        start or end coordinate falls outside the grid.

        The Manhattan heuristic is admissible (and consistent) because every
        traversable cell has cost ≥ 1, so A* returns an optimal path.
        """
        if not self._in_bounds(*start) or not self._in_bounds(*end):
            raise ValueError("start or end is outside the grid")

        if self._is_wall(*start) or self._is_wall(*end):
            return None

        if start == end:
            return [start]

        open_heap: List[Tuple[int, int, Cell]] = []
        g_cost: Dict[Cell, int] = {start: 0}
        came_from: Dict[Cell, Cell] = {}
        closed: Set[Cell] = set()

        h0 = self._heuristic(start[0], start[1], end[0], end[1])
        heapq.heappush(open_heap, (h0, 0, start))

        while open_heap:
            f, g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == end:
                path: List[Cell] = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path
            closed.add(current)

            r, c = current
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not self._in_bounds(nr, nc):
                    continue
                if self._is_wall(nr, nc):
                    continue
                neighbor: Cell = (nr, nc)
                if neighbor in closed:
                    continue
                tentative_g = g + self.grid[nr][nc]
                if neighbor in g_cost and tentative_g >= g_cost[neighbor]:
                    continue
                came_from[neighbor] = current
                g_cost[neighbor] = tentative_g
                f_new = tentative_g + self._heuristic(nr, nc, end[0], end[1])
                heapq.heappush(open_heap, (f_new, tentative_g, neighbor))

        return None
```

**Design notes driven by your requirements**

- **Cost model:** `g(start) = 0`, and each move adds `grid[neighbor]` (the cost to enter that cell). Start's own cost is *not* paid; this matches "cost to enter".
- **Heap entries:** `(f, g, cell)` — min-heap on `f` with `g` as tiebreaker for deterministic, optimal tie-breaking.
- **Re-opening avoidance:** reopening is unnecessary because Manhattan is *consistent* on this graph (adjacent cells differ by ≤ 1 in Manhattan, while edge cost ≥ 1). The `closed` check before expansion is therefore safe.
- **Bounds vs walls:** out-of-bounds → `ValueError`; walls → `None`; `start == end` (non-wall) → `[start]`.

## Tests (`test_astar_grid.py`)

```python
import pytest
from astar_grid import AStarGrid


def path_cost(grid, path):
    """Sum of costs of every cell entered after the start cell."""
    return sum(grid[r][c] for r, c in path[1:])


def assert_valid_path(grid, start, end, path):
    """Path is connected, starts at `start`, ends at `end`, and avoids walls."""
    assert path is not None
    assert path[0] == start
    assert path[-1] == end
    for r, c in path:
        assert grid[r][c] != 0, f"path visits wall cell ({r},{c})"
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1, "steps must be 4-directional"


def test_simple_path_uniform_grid():
    grid = [[1] * 5 for _ in range(5)]
    a = AStarGrid(grid)
    path = a.find_path((0, 0), (0, 4))
    assert_valid_path(grid, (0, 0), (0, 4), path)
    # Manhattan distance is 4, so minimum achievable cost is 4.
    assert path_cost(grid, path) == 4
    assert len(path) == 5  # 4 moves -> 5 cells


def test_path_around_obstacles():
    # Only column 4 connects row 0 to row 2 (rows 1 and 3 block cols 0-3).
    grid = [
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ]
    a = AStarGrid(grid)
    path = a.find_path((0, 0), (2, 0))
    assert_valid_path(grid, (0, 0), (2, 0), path)
    # Minimum route: (0,0)->(0,4) [4 moves], down 2 [2 moves], (2,4)->(2,0) [4 moves]
    assert path_cost(grid, path) == 10


def test_weighted_grid_prefers_low_cost():
    grid = [
        [1, 5, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    a = AStarGrid(grid)
    path = a.find_path((0, 0), (0, 2))
    assert_valid_path(grid, (0, 0), (0, 2), path)
    # Direct route costs 5+1 = 6; detour through row 1 costs 1+1+1+1 = 4.
    assert path_cost(grid, path) == 4
    assert (0, 1) not in path      # expensive cell avoided
    assert (1, 1) in path          # detour goes through low-cost row


def test_no_path_and_wall_endpoints():
    # (0,0) is completely isolated from (2,2) by walls.
    grid = [
        [1, 0, 1],
        [0, 0, 0],
        [1, 0, 1],
    ]
    assert AStarGrid(grid).find_path((0, 0), (2, 2)) is None

    # Start cell is a wall.
    grid_start_wall = [[0, 1], [1, 1]]
    assert AStarGrid(grid_start_wall).find_path((0, 0), (1, 1)) is None

    # End cell is a wall.
    grid_end_wall = [[1, 1], [1, 0]]
    assert AStarGrid(grid_end_wall).find_path((0, 0), (1, 1)) is None


def test_start_equals_end():
    grid = [[1, 2, 3], [4, 5, 6]]
    a = AStarGrid(grid)
    path = a.find_path((1, 2), (1, 2))
    assert path == [(1, 2)]


def test_invalid_coordinates():
    grid = [[1, 1], [1, 1]]
    a = AStarGrid(grid)
    # Row out of bounds.
    with pytest.raises(ValueError):
        a.find_path((0, 0), (5, 0))
    # Negative coordinate.
    with pytest.raises(ValueError):
        a.find_path((-1, 0), (1, 1))
    # Column out of bounds.
    with pytest.raises(ValueError):
        a.find_path((0, 0), (0, 10))
```

### Correctness summary

- **Optimality:** The start node has `g = 0`; each neighbor's `tentative_g = g(current) + grid[neighbor]`. Because `grid[neighbor] ≥ 1` and Manhattan distance changes by at most 1 per move, `h` is *consistent*, so the first time a node is popped from the open heap its `g` value is optimal. The returned path therefore minimizes the sum of costs of all entered cells.
- **Edge cases handled:** `start == end` returns `[start]`; wall endpoints return `None`; out-of-bounds (including negatives) raise `ValueError`; unreachable targets return `None`.
- **Heap semantics:** tuples `(f, g, cell)` give a min-heap ordered by `f`, with `g` and cell coordinates as deterministic tie-breakers so tests are stable.