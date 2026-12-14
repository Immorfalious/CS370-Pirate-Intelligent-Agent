import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bfs_pathfinder import shortest_path
from maze_data import MAZE


class BFSTests(unittest.TestCase):
    def test_shortest_path_on_original_maze(self):
        result = shortest_path(MAZE)
        self.assertIsNotNone(result["path"])
        self.assertEqual(result["path"][0], (0, 0))
        self.assertEqual(result["path"][-1], (7, 7))
        self.assertEqual(result["steps"], len(result["path"]) - 1)
        for a, b in zip(result["path"], result["path"][1:]):
            self.assertEqual(abs(a[0]-b[0]) + abs(a[1]-b[1]), 1)
            self.assertEqual(MAZE[b[0]][b[1]], 1)

    def test_shortest_path_in_small_open_maze(self):
        self.assertEqual(shortest_path([[1, 1], [1, 1]])["steps"], 2)

    def test_start_already_at_goal(self):
        result = shortest_path([[1]], start=(0, 0))
        self.assertEqual(result["path"], [(0, 0)])
        self.assertEqual(result["steps"], 0)

    def test_unreachable_goal(self):
        result = shortest_path([[1, 0, 1], [1, 0, 1], [1, 0, 1]], goal=(2, 2))
        self.assertIsNone(result["path"])
        self.assertIsNone(result["steps"])

    def test_reject_blocked_start(self):
        with self.assertRaises(ValueError):
            shortest_path([[0, 1], [1, 1]])

    def test_reject_blocked_goal(self):
        with self.assertRaises(ValueError):
            shortest_path([[1, 1], [1, 0]])

    def test_reject_ragged_maze(self):
        with self.assertRaises(ValueError):
            shortest_path([[1, 1], [1]])

    def test_reject_empty_maze(self):
        with self.assertRaises(ValueError):
            shortest_path([])

    def test_visited_count_reasonable(self):
        result = shortest_path(MAZE)
        self.assertGreaterEqual(result["visited_cells"], len(result["path"]))
        self.assertLessEqual(result["visited_cells"], sum(x == 1 for row in MAZE for x in row))

    def test_all_open_start_cells_reach_goal_if_connected(self):
        for row in range(8):
            for col in range(8):
                if MAZE[row][col] == 1:
                    result = shortest_path(MAZE, start=(row, col))
                    self.assertIsNotNone(result["path"], (row, col))

if __name__ == '__main__':
    unittest.main()
