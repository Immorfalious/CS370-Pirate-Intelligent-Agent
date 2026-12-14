"""Run BFS and, if a trained model is available, compare it with the pirate agent."""
import argparse
from time import perf_counter
import numpy as np
from bfs_pathfinder import shortest_path
from maze_data import MAZE


# Format the BFS results the same way each time so they are easy to compare.
def bfs_result(start=(0, 0)):
    result = shortest_path(MAZE, start=start)
    return {"method": "BFS", "success": result["path"] is not None,
            "steps": result["steps"], "elapsed_ms": result["elapsed_ms"],
            "visited_cells": result["visited_cells"], "path": result["path"]}


def learned_agent_result(model, start=(0, 0), max_steps=256):
    # Same maze and start position as BFS. This needs a trained TensorFlow model.
    from TreasureMaze import TreasureMaze
    env = TreasureMaze(np.array(MAZE, dtype=float), pirate=start)
    state = env.observe()
    began = perf_counter()
    steps = 0
    status = "not_over"
    # Stop when the game ends or when the move limit is reached.
    while steps < max_steps and status == "not_over":
        prediction = model(np.asarray(state, dtype=np.float32), training=False).numpy()[0]
        # Choose the move with the highest score from the trained model.
        action = int(np.argmax(prediction))
        state, reward, status = env.act(action)
        steps += 1
    return {"method": "Deep Q-learning", "success": status == "win",
            "steps": steps, "elapsed_ms": (perf_counter() - began) * 1000,
            "status": status}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Optional trained Keras model saved as .keras")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--start-col", type=int, default=0)
    args = parser.parse_args()
    start = args.start_row, args.start_col
    bfs = bfs_result(start)
    print(f"BFS: {'found path' if bfs['success'] else 'no path'}, "
          f"steps={bfs['steps']}, explored={bfs['visited_cells']}, "
          f"runtime={bfs['elapsed_ms']:.4f} ms")
    print("BFS path:", bfs["path"])
    # Only compare the learning agent when a trained model was actually supplied.
    if args.model:
        from tensorflow.keras.models import load_model
        learned = learned_agent_result(load_model(args.model), start=start)
        print(f"Deep Q-learning: success={learned['success']}, "
              f"steps={learned['steps']}, runtime={learned['elapsed_ms']:.4f} ms")
    else:
        print("Deep Q-learning comparison not run. No trained model was provided.")


if __name__ == "__main__":
    main()
