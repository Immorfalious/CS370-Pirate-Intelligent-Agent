# Uses BFS to find the shortest path through the maze.
# This works when every move has the same cost.
from collections import deque
from time import perf_counter

# Match the LEFT, UP, RIGHT, DOWN actions in TreasureMaze.py.
DIRECTIONS = ((0, -1), (-1, 0), (0, 1), (1, 0))


def shortest_path(maze, start=(0, 0), goal=None):
    """Return a path and search stats, or None when the treasure can't be reached."""
    # Make sure the maze and starting points are usable before searching.
    rows = len(maze)
    if rows == 0 or not maze[0]:
        raise ValueError("The maze can't be empty.")
    cols = len(maze[0])
    if any(len(row) != cols for row in maze):
        raise ValueError("Every maze row needs the same number of cells.")
    if goal is None:
        goal = (rows - 1, cols - 1)
    for label, cell in (("Start", start), ("Goal", goal)):
        if (not isinstance(cell, (tuple, list)) or len(cell) != 2 or
                any(not isinstance(part, int) for part in cell)):
            raise ValueError(f"{label} needs a row and column.")
        r, c = cell
        if not (0 <= r < rows and 0 <= c < cols) or maze[r][c] != 1:
            raise ValueError(f"{label} must be on an open cell.")

    start, goal = tuple(start), tuple(goal)
    started = perf_counter()
    # A queue checks the closest positions first. Parents let me rebuild the route.
    queue = deque([start])
    parents = {start: None}
    explored = 0

    while queue:
        current = queue.popleft()
        explored += 1
        # Once the treasure is found, follow the parent links back to the start.
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = parents[current]
            path.reverse()
            return {"path": path, "steps": len(path) - 1,
                    "visited_cells": explored,
                    "elapsed_ms": (perf_counter() - started) * 1000}
        row, col = current
        # Skip walls, edges, and cells already added to the search.
        for dr, dc in DIRECTIONS:
            neighbor = (row + dr, col + dc)
            nr, nc = neighbor
            if (0 <= nr < rows and 0 <= nc < cols and
                    maze[nr][nc] == 1 and neighbor not in parents):
                parents[neighbor] = current
                queue.append(neighbor)
    # An empty queue means there is no route to the treasure from this start.
    return {"path": None, "steps": None, "visited_cells": explored,
            "elapsed_ms": (perf_counter() - started) * 1000}
