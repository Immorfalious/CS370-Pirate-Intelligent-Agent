# Pirate Intelligent Agent — CS 499 enhancement

This is my CS 370 pirate maze project with breadth-first search added for the CS 499 capstone. The original deep Q-learning notebook is still on the main branch.

## What's different

I added BFS so I could find a shortest route using a queue and compare that with the pirate's learned moves. `bfs_pathfinder.py` has the search, `maze_data.py` holds the same maze, and `compare_agents.py` runs the comparison. I also corrected the terminal flag in the enhanced notebook so ordinary moves aren't treated like finished games.

## Trying it

Run `python -m unittest discover -s tests -v`, then `python compare_agents.py` for the BFS result. To compare the learning agent, first train a model in the notebook and save it; then pass the model to the comparison script.

BFS has been checked with automated tests. The full comparison with a trained TensorFlow model still needs to be run, so I'm not claiming that result yet.
